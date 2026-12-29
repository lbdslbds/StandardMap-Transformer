"""Assess saved models far beyond their training trajectory length without feedback of truth."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import Tensor

from .cli import resolve_device
from .data import make_splits
from .evaluation import circular_error, rollout, valid_prefix
from .experiment import _write_csv
from .retest import predictors


def moments(states: Tensor) -> Tensor:
    """Real and imaginary parts of four empirical Fourier modes at each time."""
    action, angle = states.unbind(-1)
    phases = torch.stack((action, angle, action + angle, action - angle), dim=-1)
    return torch.stack((phases.cos().mean(0), phases.sin().mean(0)), dim=-1)


def score_horizons(predictions, truth, horizons, thresholds):
    """Return prefix and disjoint block errors, plus first-crossing survival curves."""
    if predictions.shape != truth.shape or predictions.ndim != 3 or predictions.size(-1) != 2:
        raise ValueError("Expected equal (trajectories, steps, 2) tensors")
    if (
        not horizons
        or horizons[0] <= 0
        or sorted(set(horizons)) != list(horizons)
        or horizons[-1] > truth.size(1)
    ):
        raise ValueError("Expected unique increasing horizons within the forecast")
    error = circular_error(predictions, truth)
    if not torch.isfinite(error).all():
        raise FloatingPointError("Non-finite error in extended forecast")
    squared = error.square()
    gap = (moments(predictions) - moments(truth)).square().sum(-1)
    valid = {t: valid_prefix(squared, t) for t in thresholds}
    errors, survival = [], []
    start = 0
    for end in horizons:
        errors.append(
            {
                "horizon": end,
                "rollout_rmse": squared[:, :end].mean().sqrt().item(),
                "block_start": start + 1,
                "block_rmse": squared[:, start:end].mean().sqrt().item(),
                "block_cosine": error[:, start:end].cos().mean().item(),
                "block_moment_gap": gap[start:end].mean().sqrt().item(),
            }
        )
        for threshold, steps in valid.items():
            survival.append(
                {
                    "horizon": end,
                    "threshold": threshold,
                    "valid_steps": steps.clamp(max=end).float().mean().item(),
                    "valid_through_horizon": (steps >= end).float().mean().item(),
                }
            )
        start = end
    return errors, survival


def run(folder, args):
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    window = cfg["window"]
    horizon = args.horizons[-1]
    count = args.test_trajectories or cfg["test_trajectories"]
    system = cfg.get("system", "standard")
    for seed in cfg["seeds"]:
        test_seed = seed + args.offset
        _, _, test = make_splits(cfg["k"], 2, count, window + horizon, test_seed, system=system)
        test = torch.as_tensor(test, dtype=torch.float32)
        print(f"{folder.name} | seed {seed} | {count} trajectories | {horizon} steps", flush=True)
        for name, model in predictors(folder, cfg, seed, args.device):
            prefix = test[:, :window]
            predictions = torch.cat(
                [
                    rollout(model, batch.to(args.device), horizon).cpu()
                    for batch in prefix.split(cfg["batch_size"] * 2)
                ]
            )
            errors, survival = score_horizons(
                predictions, test[:, window:], args.horizons, args.thresholds
            )
            identity = {
                "condition": folder.name,
                "system": system,
                "k": cfg["k"],
                "observation": cfg["observation"],
                "model": name,
                "seed": seed,
                "test_seed": test_seed,
                "test_trajectories": count,
                "device": str(args.device),
            }
            yield identity, errors, survival


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="Training folders with saved models")
    parser.add_argument(
        "--horizons", nargs="+", type=int, default=[1, 5, 10, 25, 50, 100, 200, 400, 500]
    )
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.1, 0.3, 0.5])
    parser.add_argument(
        "--offset", type=int, default=10000, help="Add to each training seed for test data"
    )
    parser.add_argument("--test-trajectories", type=int)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "xpu", "cuda", "mps"], default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if sorted(set(args.horizons)) != args.horizons or args.horizons[0] < 1:
        parser.error("Use increasing positive horizons")
    if len(set(args.thresholds)) != len(args.thresholds) or not all(
        0 < t <= math.pi for t in args.thresholds
    ):
        parser.error("Use unique thresholds in (0, pi]")
    if (
        args.offset < 0
        or args.threads < 1
        or (args.test_trajectories is not None and args.test_trajectories <= 0)
    ):
        parser.error("Expected a nonnegative offset and positive thread and trajectory counts")
    if len(set(p.name for p in args.folders)) < len(args.folders):
        parser.error("Condition folders must have distinct names")
    args.device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    dest = args.output_dir
    if any((dest / name).exists() for name in ("long_horizon.json", "errors.csv", "survival.csv")):
        parser.error("Use a fresh output directory to preserve the existing evaluation")
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "long_horizon.json").write_text(
        json.dumps(vars(args), default=str, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    errors, survival = [], []
    for folder in args.folders:
        for identity, scores, times in run(folder, args):
            errors.extend({**identity, **s} for s in scores)
            survival.extend({**identity, **s} for s in times)
        _write_csv(dest / "errors.csv", errors)
        _write_csv(dest / "survival.csv", survival)
    print(f"Long-horizon results saved to {dest.resolve()}")


if __name__ == "__main__":
    main()
