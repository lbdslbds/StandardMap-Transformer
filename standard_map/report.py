"""Build a portable, offline comparison from completed experiment tables."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .compute import training_work
from .plots import COLORS, LABELS


def read_rows(file: Path) -> list[dict]:
    with file.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sensitivity(rows: list[dict]) -> dict:
    """Compare the lowest and highest FTLE quarters within each paired seed."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["model"], row["seed"]].append((float(row["ftle"]), float(row["valid_steps"])))
    results = defaultdict(list)
    for (name, _), items in grouped.items():
        ordered = np.array(items)
        ordered = ordered[ordered[:, 0].argsort(kind="stable")]
        count = len(items) // 4
        if count and ordered[0, 0] < ordered[-1, 0]:
            results[name].append([ordered[:count, 1].mean(), ordered[-count:, 1].mean()])
    return {name: np.mean(values, axis=0).tolist() for name, values in results.items()}


def _condition(folder: Path, tests: list[dict], agreement: list[dict]) -> dict:
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))

    def matches(row):
        return float(row["k"]) == cfg["k"] and row["observation"] == cfg["observation"]

    curves = defaultdict(dict)
    for row in read_rows(folder / "horizon.csv"):
        curves[row["model"]][int(row["seed"]), int(row["step"])] = float(row["rmse"])
    paired = {r["model"]: r for r in tests if matches(r)}
    rank = next((r for r in agreement if matches(r)), {})
    groups = sensitivity(read_rows(folder / "trajectories.csv"))
    widths = {
        m["model"]: int(m.get("hidden") or cfg["hidden"]) for m in read_rows(folder / "metrics.csv")
    }
    models = []
    for row in read_rows(folder / "summary.csv"):
        name = row["model"]
        if int(row["runs"]) != len(cfg["seeds"]):
            raise ValueError(f"Incomplete experiment: {folder}")
        scores = np.array(
            [
                [curves[name][seed, step] for step in range(1, cfg["horizon"] + 1)]
                for seed in cfg["seeds"]
            ]
        )
        test = paired.get(name)
        work = training_work(name, cfg, widths[name])
        models.append(
            {
                "id": name,
                "label": LABELS[name],
                "color": COLORS[name],
                "parameters": int(row["parameters"]),
                "mse": float(row["one_step_mse_mean"]),
                "rmse": float(row["rollout_rmse_mean"]),
                "std": float(row["rollout_rmse_std"]),
                "valid": float(row["valid_steps_mean"]),
                "quarters": groups.get(name),
                "seconds": float(row["train_seconds_mean"]),
                "gmacs": work["train_forward_gmacs"],
                "updates": work["updates"],
                "windows": work["train_windows"],
                "curve": scores.mean(axis=0).tolist(),
                "p": float(test["p_holm"]) if test else None,
                "wins": int(test["wins"]) if test else None,
            }
        )
    if {m["id"] for m in models} != set(cfg["models"]):
        raise ValueError(f"Model list does not match {folder}")
    return {
        "system": cfg.get("system", "standard"),
        "k": cfg["k"],
        "observation": cfg["observation"],
        "horizon": cfg["horizon"],
        "threshold": cfg["threshold"],
        "window": cfg["window"],
        "seeds": len(cfg["seeds"]),
        "trajectories": cfg["test_trajectories"],
        "epochs": cfg["epochs"],
        "budget": cfg.get("parameter_budget"),
        "hidden": cfg["hidden"],
        "device": cfg["device"],
        "models": models,
        "agreement": float(rank["rollout_rmse"]) if rank.get("rollout_rmse") else None,
    }


def write_report(roots: list[Path], output: Path, *, link_to_study: bool = False) -> None:
    """Read a single run, a K/observation sweep, or several comparable sweeps."""

    def optional(file):
        return read_rows(file) if file.exists() else []

    conditions = []
    for root in roots:
        pairs = optional(root / "paired.csv")
        agreement = optional(root / "rank_agreement.csv")
        folders = (
            [root]
            if (root / "config.json").is_file()
            else [file.parent for file in sorted(root.glob("k-*/config.json"))]
        )
        if not folders:
            raise ValueError(f"No experiment in {root}")
        for folder in folders:
            conditions.append(_condition(folder, pairs, agreement))

    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    if link_to_study:
        template = template.replace(
            "<!-- study-navigation -->",
            '<nav aria-label="研究结果"><a href="study.html">训练预算</a>'
            '<a href="study.html#deployment">按精度估成本</a>'
            '<a href="study.html#long">500 步预测</a>'
            '<a href="study.html#observed">真实观测</a></nav>',
        )
    data = json.dumps(conditions, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(template.replace("__DATA__", data.replace("<", r"\u003c")), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="Completed experiment folders")
    parser.add_argument("--output", type=Path, help="Default: report.html in the first folder")
    options = parser.parse_args()
    write_report(options.roots, options.output or options.roots[0] / "report.html")
