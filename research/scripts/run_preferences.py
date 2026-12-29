"""Select per-model history and learning rate on separate seeds before the final test."""

import argparse
import json
import os
import platform
from itertools import product
from pathlib import Path

import numpy as np
import torch

from standard_map.cli import resolve_device
from standard_map.compute import projection_macs
from standard_map.data import make_splits
from standard_map.evaluation import evaluate
from standard_map.experiment import _device_name, _fit, _write_csv
from standard_map.models import build_model, encode
from standard_map.report import read_rows

from .checkpoints import collect_jobs
from .records import grouped
from .run_scaling import LEARNED, STRENGTHS
from .stats import summarize

CALIBRATION = tuple(range(901, 905))
EVALUATION = tuple(range(911, 923))
WINDOWS = (1, 8, 32)
RATES = (0.0005, 0.002, 0.008)
FIXED = (8, 0.002)
TARGETS = 88
POLICIES = ("fixed", "rate", "mac_limited", "joint")
SETTINGS = ("k", "model", "window", "lr", "parameters", "projection_macs", "train_forward_gmacs")
SCORES = ("one_step_mse", "rollout_rmse", "valid_steps")


def aligned_views(path, window):
    """After the crop, window t predicts the identical original target across all histories."""
    if window not in WINDOWS or path.shape[1] != max(WINDOWS) + TARGETS:
        raise ValueError("Unexpected context study dimensions")
    return path[:, max(WINDOWS) - window :]


def prepare_data(k, seed, device, calibrate):
    """Share identical targets across the fixed-epoch and timed history searches."""
    train, val, test = make_splits(k, 192, 1 if calibrate else 128, max(WINDOWS) + TARGETS, seed)
    # Search scores are on the validation split. No held-out trajectories enter calibration.
    return (
        encode(torch.as_tensor(train, dtype=torch.float32)).to(device),
        encode(torch.as_tensor(val, dtype=torch.float32)).to(device),
        torch.as_tensor(val if calibrate else test, dtype=torch.float32).to(device),
    )


def fit_one(args, arrays, seed, name, window, lr):
    train, val, score = (aligned_views(arr, window) for arr in arrays)
    cfg = argparse.Namespace(
        window=window,
        lr=lr,
        device=args.device,
        epochs=args.epochs,
        batch_size=512,
        quiet=True,
        checkpoint_epochs=[],
        selection_interval=1,
    )
    torch.manual_seed(seed)
    model = build_model(name, window, 64, 1, 4, 0.05).to(args.device)
    trace, best, duration, _, batches = _fit(model, train, val, cfg, seed)
    result = evaluate(model, score, window, 50, 1024, args.device, 0.3)[0]
    macs = projection_macs(name, window, 64, 1)
    return {
        "model": name,
        "window": window,
        "lr": lr,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "projection_macs": macs,
        "train_forward_gmacs": macs * len(train) * TARGETS * args.epochs / 1e9,
        "updates": batches * args.epochs,
        "best_epoch": best,
        "val_loss": trace[best - 1]["val_loss"],
        "train_seconds": duration,
        **{m: result[m] for m in SCORES},
    }


def calibration_grid(rows):
    return summarize(rows, SETTINGS, ("train_seconds", *SCORES))


def choose(grid):
    """Only use rolling validation error. Break exact ties with fewer MACs, window and rate."""
    choices = []
    for (k, name), group in grouped(grid, ("k", "model")).items():
        (reference,) = [r for r in group if (int(r["window"]), float(r["lr"])) == FIXED]
        pools = {
            "fixed": [reference],
            "rate": [r for r in group if int(r["window"]) == FIXED[0]],
            "mac_limited": [
                r for r in group if int(r["projection_macs"]) <= int(reference["projection_macs"])
            ],
            "joint": group,
        }
        for policy, pool in pools.items():
            best = min(
                pool,
                key=lambda r: (
                    r["rollout_rmse_mean"],
                    int(r["projection_macs"]),
                    int(r["window"]),
                    float(r["lr"]),
                ),
            )
            choices.append(
                {
                    "k": k,
                    "model": name,
                    "policy": policy,
                    "candidates": len(pool),
                    "window": best["window"],
                    "lr": best["lr"],
                    "validation_rmse": best["rollout_rmse_mean"],
                }
            )
    return choices


def jobs_for(k, models, plan=None):
    if plan is None:
        return list(product(models, WINDOWS, RATES))
    # Identical selections from multiple policies share one fit.
    return sorted(
        {(r["model"], int(r["window"]), float(r["lr"])) for r in plan if float(r["k"]) == k}
    )


def collect_block(args, phase, k, seed, jobs):
    path = args.output_dir / f"{phase}-k{k}-s{seed}.csv"
    expected = [
        [
            {
                "phase": phase,
                "k": k,
                "seed": seed,
                "position": pos,
                "model": name,
                "window": w,
                "lr": lr,
            }
        ]
        for pos, (name, w, lr) in enumerate(jobs, 1)
    ]
    arrays = None if path.exists() else prepare_data(k, seed, args.device, phase == "calibration")

    def run(pos):
        result = fit_one(args, arrays, seed, *jobs[pos - 1])
        return [{"phase": phase, "k": k, "seed": seed, "position": pos, **result}]

    return collect_jobs(path, expected, run)


def run_phase(args, plan=None):
    phase = "calibration" if plan is None else "test"
    records = []
    for seed in args.calibration_seeds if plan is None else args.test_seeds:
        rng = np.random.default_rng(seed + 9823)
        for k in rng.permutation(args.k).tolist():
            jobs = jobs_for(k, args.models, plan)
            rng.shuffle(jobs)
            records.extend(collect_block(args, phase, k, seed, jobs))
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "xpu", "cuda", "mps"], default="auto")
    parser.add_argument("--models", choices=LEARNED, nargs="+", default=LEARNED)
    parser.add_argument("--k", type=float, nargs="+", default=STRENGTHS)
    parser.add_argument("--calibration-seeds", type=int, nargs="+", default=CALIBRATION)
    parser.add_argument("--test-seeds", type=int, nargs="+", default=EVALUATION)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=Path("results/preferences-16ep"))
    args = parser.parse_args(argv)
    if set(args.test_seeds) & set(args.calibration_seeds):
        parser.error("Calibration and test seeds must be disjoint")
    if args.epochs < 1 or any(
        len(set(z)) != len(z)
        for z in (args.models, args.k, args.calibration_seeds, args.test_seeds)
    ):
        parser.error("Use positive epochs and unique model, K and seed values")
    if min(*args.test_seeds, *args.calibration_seeds) < 0 or not np.isfinite(args.k).all():
        parser.error("Use nonnegative seeds and finite K")
    args.device = resolve_device(args.device)
    torch.set_num_threads(4)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    settings = args.output_dir / "settings.json"
    cfg = {
        **vars(args),
        "device_name": _device_name(args.device),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_disable_native_jit": os.getenv("TORCH_DISABLE_NATIVE_JIT", "0"),
        "rates": RATES,
        "windows": WINDOWS,
        "targets": TARGETS,
        "train": 153,
        "validation": 39,
        "test": 128,
        "batch_size": 512,
        "hidden": 64,
        "layers": 1,
        "heads": 4,
        "dropout": 0.05,
        "threshold": 0.3,
        "horizon": 50,
    }
    text = json.dumps(cfg, default=str, indent=2) + "\n"
    if settings.exists() and settings.read_text(encoding="utf-8") != text:
        parser.error("Settings changed, use a new --output-dir")
    settings.write_text(text, encoding="utf-8")
    calibration = run_phase(args)
    plan = choose(calibration_grid(calibration))
    # Freeze the plan before any test run, including after an interruption.
    plans = args.output_dir / "plan.csv"
    if plans.exists():
        if read_rows(plans) != [{k: str(v) for k, v in row.items()} for row in plan]:
            raise ValueError("Existing plan conflicts with calibration")
    else:
        _write_csv(plans, plan)
    print(f"Frozen {len(plan)} choices. Testing independent seeds.", flush=True)
    tests = run_phase(args, plan)
    print(f"Verified {len(calibration)} calibration fits and {len(tests)} distinct test fits.")


if __name__ == "__main__":
    main()
