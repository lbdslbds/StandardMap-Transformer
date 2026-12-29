"""Audit and export the runs in docs/benchmark.md. Run from the repository root."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

from standard_map.benchmark import adjust_holm, all_pairs
from standard_map.plots import LABELS
from standard_map.report import read_rows, sensitivity, write_report

from .stats import score_matrix, summarize, transfer

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path("results")
DEST = Path("docs/results")
STRENGTHS = (0.2, 1.5, 5.0)


def save(name, rows):
    with (DEST / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model"], row["seed"]].append(row)
    return grouped


def audit(folder):
    """Check coverage, alignment, reductions and validation-only checkpoint selection."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    metrics = read_rows(folder / "metrics.csv")
    series = group_rows(read_rows(folder / "horizon.csv"))
    paths = read_rows(folder / "trajectories.csv")
    grouped_paths = group_rows(paths)
    history = (
        group_rows(read_rows(folder / "history.csv")) if (folder / "history.csv").exists() else {}
    )
    expected = {(name, seed) for seed in config["seeds"] for name in config["models"]}
    assert len(metrics) == len(expected)
    assert {(r["model"], int(r["seed"])) for r in metrics} == expected
    for row in metrics:
        key = row["model"], row["seed"]
        forecasts = series[key]
        trajectories = grouped_paths[key]
        assert [int(r["step"]) for r in forecasts] == list(range(1, config["horizon"] + 1))
        assert [int(r["trajectory"]) for r in trajectories] == list(
            range(config["test_trajectories"])
        )
        for group in (forecasts, trajectories):
            rms = np.sqrt(np.mean([float(r["rmse"]) ** 2 for r in group]))
            np.testing.assert_allclose(rms, float(row["rollout_rmse"]), rtol=2e-5)
        np.testing.assert_allclose(
            np.mean([float(r["valid_steps"]) for r in trajectories]), float(row["valid_steps"])
        )
        if int(row["parameters"]):
            trace = history[key]
            assert len(trace) == config["epochs"]
            interval = config.get("selection_interval", 1)
            eligible = trace[interval - 1 :: interval] or trace
            best = min(eligible, key=lambda r: float(r["val_loss"]))
            assert int(best["epoch"]) == int(row["best_epoch"])
    for r in read_rows(folder / "summary.csv"):
        for metric in ("one_step_mse", "rollout_rmse", "valid_steps"):
            vals = [float(m[metric]) for m in metrics if m["model"] == r["model"]]
            np.testing.assert_allclose(np.mean(vals), float(r[metric + "_mean"]))
    print(f"Verified {folder}: {len(metrics)} runs")
    return metrics, sensitivity(paths)


def robustness(k, metrics):
    """Compare seed means for trainable models across the three evaluation sets."""

    def keys(table):
        return {(r["model"], r["seed"]) for r in table}

    groups = {"xpu": metrics}
    for tag in ("replay", "fresh"):
        file = ROOT / "audit" / f"cpu-k{str(k).replace('.', '')}-{tag}.csv"
        rows = read_rows(file)
        assert len(rows) == len(metrics) and keys(rows) == keys(metrics)
        assert all(
            int(r["test_seed"]) - int(r["seed"]) == (10000 if tag == "fresh" else 0) for r in rows
        )
        groups[tag] = rows

    names = sorted({r["model"] for r in metrics if int(r["parameters"])})
    result = []
    for name in names:
        row = {"k": k, "model": name}
        for key in ("one_step_mse", "rollout_rmse", "valid_steps"):
            for tag, table in groups.items():
                row[f"{tag}_{key}"] = np.mean([float(r[key]) for r in table if r["model"] == name])
        result.append(row)
    return result


def transfer_tables(all_scores, targets, expected_seeds=12):
    comparisons, positions = [], []
    for system, scores in targets.items():
        names = sorted({row["model"] for row in scores})
        assert len(names) == 10
        for metric in ("one_step_mse", "rollout_rmse", "valid_steps"):
            source = []
            for k in STRENGTHS:
                seeds, matrix = score_matrix([r for r in all_scores if r["k"] == k], names, metric)
                assert seeds == list(range(101, 113))
                source.append(matrix)
            test_seeds, target = score_matrix(scores, names, metric)
            assert len(test_seeds) == expected_seeds and not set(seeds).intersection(test_seeds)
            stats, src_rank, dst_rank = transfer(np.array(source), target)
            identity = {"system": system, "metric": metric}
            comparisons.append({**identity, **stats})
            positions.extend(
                {**identity, "model": name, "source_mean_rank": src, "target_rank": dst}
                for name, src, dst in zip(names, src_rank, dst_rank, strict=True)
            )
    return comparisons, positions


def draw_overview(rows):
    """Use within-column shading only for rank. Print the actual means."""
    metrics = [
        ("one_step_mse", "One-step MSE", "rad²  /  lower is better"),
        ("rollout_rmse", "50-step RMSE", "rad  /  lower is better"),
        ("valid_steps", "Valid forecast length", "steps  /  higher is better"),
    ]
    names = sorted(
        LABELS,
        key=lambda n: next(
            float(r["rollout_rmse_mean"]) for r in rows if float(r["k"]) == 1.5 and r["model"] == n
        ),
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 7.7))
    fig.subplots_adjust(top=0.755, bottom=0.12, left=0.145, right=0.98, wspace=0.12)
    fig.text(
        0.025,
        0.935,
        "Standard map   /   Trajectory forecasting",
        weight="bold",
        fontsize=21,
        color="#142e45",
    )
    fig.text(
        0.025,
        0.89,
        "12 paired seeds    •    128 test trajectories per seed    •    8 observed states    •    full state input",
        fontsize=12,
        color="#45596b",
    )
    for ax, (metric, title, units) in zip(axes, metrics, strict=True):
        values = {(float(r["k"]), r["model"]): float(r[metric + "_mean"]) for r in rows}
        v = np.array([[values[k, n] for k in STRENGTHS] for n in names])
        order = (-v if metric == "valid_steps" else v).argsort(axis=0).argsort(axis=0)
        ax.imshow(
            0.05 + (1 - order / (len(names) - 1)) * 0.85,
            vmin=0,
            vmax=1,
            cmap="Blues",
            aspect="auto",
        )
        ax.text(0, 1.13, title, fontsize=14, weight="bold", color="#142e45", transform=ax.transAxes)
        ax.text(0, 1.08, units, fontsize=10, color="#45596b", transform=ax.transAxes)
        ax.set_xticks(range(3), [f"K = {k:g}" for k in STRENGTHS])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names] if ax is axes[0] else [])
        ax.tick_params(length=0, pad=8, labelsize=11)
        for edge in ax.spines.values():
            edge.set_visible(False)
        for i, j in np.ndindex(v.shape):
            value = v[i, j]
            label = (
                f"{value:.3g}"
                if metric == "one_step_mse"
                else f"{value:.3f}"
                if metric == "rollout_rmse"
                else f"{value:.2f}"
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=10.5,
                color="white" if order[i, j] < 5 else "#132e46",
                weight="bold" if order[i, j] == 0 else "normal",
            )
    fig.text(
        0.025,
        0.045,
        "Numbers are seed means. Darker cells rank higher within each column. Shading does not indicate statistical significance.",
        fontsize=11,
        color="#45596b",
    )
    fig.savefig(DEST / "overview.png", dpi=150)
    plt.close(fig)


def lorenz_scores():
    root = ROOT / "lorenz"
    settings = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    scores = read_rows(root / "metrics.csv")
    history = group_rows(read_rows(root / "history.csv"))
    assert settings["seeds"] == list(range(801, 813)) and len(scores) == 120
    normalization = read_rows(root / "normalization.csv")
    assert {int(row["seed"]) for row in normalization} == set(range(801, 813))
    assert len(normalization) == 12
    save("lorenz_normalization.csv", normalization)
    for row in scores:
        trace = history[row["model"], row["seed"]]
        assert len(trace) == 16
        assert 1 + np.argmin([float(s["val_loss"]) for s in trace]) == int(row["best_epoch"])
    save("lorenz_seeds.csv", scores)
    save(
        "lorenz.csv",
        summarize(
            scores,
            ("model", "parameters"),
            (
                "one_step_mse",
                "rollout_rmse",
                "valid_steps",
                "valid_through_horizon",
                "max_abs_zscore",
            ),
        ),
    )
    return scores


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    primary = ROOT / "main"
    means = read_rows(primary / "benchmark.csv")
    all_scores, checks, quarters, pairwise = [], [], [], []
    for k in STRENGTHS:
        rows, groups = audit(primary / f"k-{k}-full")
        typed = [{**r, "rollout_rmse": float(r["rollout_rmse"])} for r in rows]
        pairwise.extend({"k": k, **r} for r in all_pairs(typed))
        for row in rows:
            if "hidden" not in row:
                row["hidden"] = 64 if int(row["parameters"]) and row["model"] != "linear" else ""
        all_scores.extend({"k": k, **r} for r in rows)
        checks.extend(robustness(k, rows))
        quarters.extend(
            {"k": k, "model": n, "low_ftle_steps": v[0], "high_ftle_steps": v[1]}
            for n, v in groups.items()
        )
    adjust_holm(pairwise)
    save("pairwise.csv", pairwise)
    auxiliary = []
    targets = {}
    for study in ("observations", "controls", "matched", "reversal", "harper", "cat"):
        folder = ROOT / study
        configs = (
            [folder / "config.json"]
            if (folder / "config.json").exists()
            else sorted(folder.glob("k-*/config.json"))
        )
        assert configs, f"Missing {study} data"
        for config in configs:
            cfg = json.loads(config.read_text(encoding="utf-8"))
            scores, _ = audit(config.parent)
            auxiliary.extend(
                {"study": study, "k": cfg["k"], "observation": cfg["observation"], **row}
                for row in scores
            )
            if study in ("harper", "cat"):
                targets[study] = scores
    save("auxiliary_seeds.csv", auxiliary)
    targets["lorenz63"] = lorenz_scores()
    transfer_metrics, positions = transfer_tables(all_scores, targets)
    save("transfer.csv", transfer_metrics)
    save("transfer_ranks.csv", positions)
    save("seeds.csv", all_scores)
    save("retest.csv", checks)
    save("sensitivity.csv", quarters)
    for name in ("benchmark", "paired", "rank_agreement"):
        save(f"{name}.csv", read_rows(primary / f"{name}.csv"))
    for name in ("controls", "observations", "reversal"):
        save(f"{name}.csv", read_rows(ROOT / name / "benchmark.csv"))
    save("matched.csv", read_rows(ROOT / "matched" / "summary.csv"))
    draw_overview(means)
    reports = [
        primary,
        ROOT / "observations",
        ROOT / "matched",
        ROOT / "reversal",
        ROOT / "harper",
        ROOT / "cat",
    ]
    if (ROOT / "k-sweep" / "benchmark.csv").is_file():
        reports.insert(1, ROOT / "k-sweep")
    write_report(reports, DEST / "report.html", link_to_study=True)


if __name__ == "__main__":
    main()
