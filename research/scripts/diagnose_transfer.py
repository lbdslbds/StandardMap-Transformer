"""Post-hoc trajectory diagnostics using the frozen nonperiodic transfer weights."""

import argparse
import math
from pathlib import Path

import torch

from standard_map.evaluation import rollout, valid_prefix
from standard_map.experiment import _write_csv
from standard_map.report import read_rows

from .held_out_systems import SEEDS, data
from .run_prospective import CONFIG, architecture
from .run_scaling import LEARNED
from .stats import summarize

ENDS = (1, 5, 10, 20, 50)
FIELDS = (
    "rollout_rmse",
    "block_rmse",
    "valid_steps",
    "prediction_rms",
    "target_rms",
    "prediction_spread",
    "target_spread",
)


def diagnose(forecast, target):
    """Separate distance from the training mean and diversity between initial conditions."""

    def rms(x):
        return x.square().mean().sqrt().item()

    def spread(x):
        return rms(x - x.mean(dim=0, keepdim=True))

    if forecast.shape != target.shape or target.ndim != 3 or target.shape[1] != ENDS[-1]:
        raise ValueError("Expected paired, 50-step trajectories")
    predicted, truth = forecast.double(), target.double()
    delta = predicted - truth
    if not torch.isfinite(delta).all():
        raise FloatingPointError("Non-finite forecast or target")
    valid = valid_prefix(delta.square(), CONFIG["threshold"])
    start = 0
    rows = []
    for end in ENDS:
        a, b = predicted[:, start:end], truth[:, start:end]
        rows.append(
            {
                "start": start + 1,
                "horizon": end,
                "rollout_rmse": rms(delta[:, :end]),
                "block_rmse": rms(a - b),
                "valid_steps": valid.clamp_max(end).double().mean().item(),
                "prediction_rms": rms(a),
                "target_rms": rms(b),
                "prediction_spread": spread(a),
                "target_spread": spread(b),
            }
        )
        start = end
    return rows


def replay(folder, system, seed):
    """Rebuild the original test data without passing targets to any trained model."""
    *_, test, mean, std = data(system, seed)
    transform = read_rows(folder / "normalization.csv")
    for i, record in enumerate(transform):
        if not (float(record["mean"]) == mean[i] and float(record["std"]) == std[i]):
            raise ValueError(f"Different training normalization at {folder}")
    args = argparse.Namespace(**CONFIG, device=torch.device("cpu"))
    states = torch.tensor(test, dtype=torch.float32)
    initial = states[:, : args.window]
    truth = states[:, args.window : args.window + args.horizon]
    raw = {r["model"]: r for r in read_rows(folder / "metrics.csv")}
    rows = []
    for name in (*LEARNED, "train_mean", "persistence"):
        if name == "train_mean":
            prediction = torch.zeros_like(truth)
        elif name == "persistence":
            prediction = initial[:, -1:].expand_as(truth)
        else:
            model = architecture(name, test.shape[-1], args)
            model.load_state_dict(
                torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
            )
            prediction = rollout(model, initial, args.horizon)
        records = diagnose(prediction, truth)
        if name in LEARNED:
            for field in ("rollout_rmse", "valid_steps"):
                if not math.isclose(records[-1][field], float(raw[name][field]), abs_tol=1e-10):
                    raise ValueError(
                        f"Replay differs from original score at {folder} {name} {field}"
                    )
        rows.extend({"system": system, "model": name, "seed": seed, **r} for r in records)
    return rows


def main():
    torch.set_num_threads(4)
    rows = []
    for system, seeds in SEEDS.items():
        for seed in seeds:
            folder = Path("results/prospective") / f"{system}-{seed}"
            rows.extend(replay(folder, system, seed))
        print(f"Replayed {len(seeds)} matched trials on {system}", flush=True)
    stats = summarize(rows, ("system", "model", "start", "horizon"), FIELDS)
    dest = Path("docs/results")
    _write_csv(dest / "transfer_paths_seeds.csv", rows)
    _write_csv(dest / "transfer_paths.csv", stats)
    print(f"Verified {len(rows)} forecast intervals and {len(stats)} summaries.")


if __name__ == "__main__":
    main()
