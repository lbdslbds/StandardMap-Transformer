"""Replay every matched-update model for 500 steps on a disjoint set of initial states."""

import argparse
import json
import math
from itertools import product
from pathlib import Path

import torch

from standard_map.cli import resolve_device
from standard_map.experiment import _device_name, _write_csv
from standard_map.long_horizon import run
from standard_map.report import read_rows

from .records import grouped
from .run_scaling import BUDGETS, LEARNED, SEEDS, STRENGTHS
from .stats import summarize

HORIZONS = (1, 5, 10, 25, 50, 100, 200, 400, 500)
OFFSET = 30000
MEASURES = (
    "rollout_rmse",
    "block_rmse",
    "block_cosine",
    "block_moment_gap",
    "valid_steps",
    "valid_through_horizon",
)


def check_case(rows, cfg):
    expected = set(cfg["models"])
    index = grouped(rows, ("model",))
    if {name for (name,) in index} != expected:
        raise ValueError("Missing model in matched-update replay")
    for (name,), series in index.items():
        if tuple(int(r["horizon"]) for r in series) != HORIZONS:
            raise ValueError(f"Incomplete horizons for {name}")
        valid, alive, energy, start = 0, 1, 0, 0
        for row in series:
            horizon = int(row["horizon"])
            if (
                int(row["seed"]) != cfg["seeds"][0]
                or int(row["test_seed"]) != int(row["seed"]) + OFFSET
            ):
                raise ValueError("Training and new test seeds disagree")
            if (
                float(row["k"]) != cfg["k"]
                or int(row["factor"]) != cfg["train_multiplier"]
                or int(row["train_count"]) != cfg["train_count"]
                or int(row["updates"]) != 768
                or int(row["test_trajectories"]) != 128
                or float(row["threshold"]) != 0.3
                or int(row["budget"]) != (0 if name == "linear" else cfg["parameter_budget"])
            ):
                raise ValueError("Mismatched replay conditions")
            if not all(math.isfinite(float(row[m])) for m in MEASURES):
                raise ValueError("Nonfinite trajectory score")
            if (
                not valid <= float(row["valid_steps"]) <= horizon
                or not 0 <= float(row["valid_through_horizon"]) <= alive
            ):
                raise ValueError("Inconsistent valid horizons")
            valid = float(row["valid_steps"])
            alive = float(row["valid_through_horizon"])
            if int(row["block_start"]) != start + 1:
                raise ValueError("Misaligned forecast block")
            energy += (horizon - start) * float(row["block_rmse"]) ** 2
            if not math.isclose(
                math.sqrt(energy / horizon), float(row["rollout_rmse"]), abs_tol=2e-6
            ):
                raise ValueError("Disjoint block errors do not reconstruct full error")
            start = horizon


def replay_case(folder, cfg, args):
    final = {r["model"]: r for r in read_rows(folder / "budgets.csv") if int(r["updates"]) == 768}
    if set(final) != set(cfg["models"]) or any(
        int(r["epochs"]) != cfg["epochs"] for r in final.values()
    ):
        raise ValueError(f"Expected validation-best weights at 768 updates in {folder}")
    rows = []
    for identity, errors, survival in run(folder, args):
        name = identity["model"]
        for error, valid in zip(errors, survival, strict=True):
            if error["horizon"] != valid["horizon"]:
                raise ValueError("Mismatched score and survival horizons")
            rows.append(
                {
                    "k": cfg["k"],
                    "model": name,
                    "seed": identity["seed"],
                    "test_seed": identity["test_seed"],
                    "test_trajectories": identity["test_trajectories"],
                    "budget": cfg["parameter_budget"] if name != "linear" else 0,
                    "parameters": final[name]["parameters"],
                    "factor": cfg["train_multiplier"],
                    "train_count": cfg["train_count"],
                    "updates": 768,
                    "best_epoch": final[name]["best_epoch"],
                    **error,
                    **valid,
                }
            )
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "xpu", "cuda", "mps"], default="auto")
    parser.add_argument("--input-dir", type=Path, default=Path("results/scaling"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/scale-long"))
    parser.add_argument("--export-dir", type=Path, default=Path("docs/results"))
    args = parser.parse_args(argv)
    args.offset = OFFSET
    args.thresholds = [0.3]
    args.horizons = HORIZONS
    args.test_trajectories = 128
    args.device = resolve_device(args.device)
    torch.set_num_threads(4)
    root = args.output_dir
    root.mkdir(exist_ok=True, parents=True)
    settings = root / "settings.json"
    text = (
        json.dumps(
            {
                **vars(args),
                "torch": str(torch.__version__),
                "device_name": _device_name(args.device),
            },
            default=str,
            indent=2,
        )
        + "\n"
    )
    if settings.exists() and settings.read_text(encoding="utf-8") != text:
        parser.error("Replay settings changed. Choose a fresh --output-dir")
    settings.write_text(text, encoding="utf-8")
    export_cases(args.input_dir, root, args.export_dir, replay=args)


def export_cases(training, root, destination, *, replay=None):
    """Audit every saved case. Only an explicit replay request can run missing predictions."""
    all_rows = []
    for seed, k, factor, budget in product(SEEDS, STRENGTHS, (1, 8), BUDGETS):
        case = training / f"k-{k}-p{budget}-x{factor}-s{seed}"
        run = (case / "completed.txt").read_text(encoding="utf-8").strip()
        if not run.startswith("run-") or not run.removeprefix("run-").isdigit():
            raise ValueError(f"Unexpected run directory at {case}")
        folder = case / run
        cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        expected = set(LEARNED) if budget == BUDGETS[0] else set(LEARNED) - {"linear"}
        if (
            set(cfg["models"]) != expected
            or cfg["seeds"] != [seed]
            or cfg["parameter_budget"] != budget
            or cfg["k"] != k
            or cfg["train_count"] != 153 * factor
            or cfg["window"] != 8
            or cfg["system"] != "standard"
            or cfg["observation"] != "full"
        ):
            raise ValueError(f"Unexpected training configuration: {folder}")
        out = root / (case.name + ".csv")
        if not out.exists():
            if replay is None:
                raise FileNotFoundError(f"Missing recorded long forecast at {out}")
            print(f"Replay {case.name}", flush=True)
            rows = replay_case(folder, cfg, replay)
            check_case(rows, cfg)
            tmp = out.with_suffix(".partial")
            _write_csv(tmp, rows)
            tmp.replace(out)
        data = read_rows(out)
        check_case(data, cfg)
        all_rows.extend(data)
    summary = summarize(
        all_rows,
        (
            "k",
            "model",
            "budget",
            "parameters",
            "factor",
            "train_count",
            "updates",
            "horizon",
            "block_start",
            "threshold",
        ),
        MEASURES,
    )
    if any(row["runs"] != len(SEEDS) for row in summary):
        raise ValueError("Missing training repeats")
    destination.mkdir(exist_ok=True, parents=True)
    _write_csv(destination / "scale_long_seeds.csv", all_rows)
    _write_csv(destination / "scale_long.csv", summary)
    print(f"Verified {len(all_rows)} long-forecast measurements")


if __name__ == "__main__":
    main()
