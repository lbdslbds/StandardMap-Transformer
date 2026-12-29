"""A non-periodic, three-feature transfer check independent of the torus simulators."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn

from standard_map.cli import parse_args
from standard_map.evaluation import rollout, valid_prefix
from standard_map.experiment import _device_name, _write_csv, training_components
from standard_map.models import build_backbone
from standard_map.training import WindowBatches, train_model

from .run_scaling import LEARNED

SEEDS = tuple(range(801, 813))
DT = 0.005
STRIDE = 10
BURN = 4000


def rhs(state):
    x, y, z = np.moveaxis(state, -1, 0)
    return np.stack((10 * (y - x), x * (28 - z) - y, x * y - 8 * z / 3), axis=-1)


def rk4(state, dt=DT, field=rhs):
    """One classical fourth-order Runge–Kutta step, vectorized over initial states."""
    a = field(state)
    b = field(state + dt * a / 2)
    c = field(state + dt * b / 2)
    d = field(state + dt * c)
    return state + dt * (a + 2 * b + 2 * c + d) / 6


def make_data(seed, train=153, validation=39, test=128, steps=96, burn=BURN):
    streams = np.random.SeedSequence(seed).spawn(2)
    initial = [
        np.random.default_rng(stream).uniform([-15, -20, 5], [15, 20, 45], size=(n, 3))
        for stream, n in zip(streams, [train + validation, test], strict=True)
    ]
    state = np.concatenate(initial)
    for _ in range(burn):
        state = rk4(state)
    points = []
    for _ in range(steps):
        for _ in range(STRIDE):
            state = rk4(state)
        points.append(state)
    values = np.stack(points, axis=1)
    mean = values[:train].mean(axis=(0, 1))
    std = values[:train].std(axis=(0, 1))
    normalized = (values - mean) / std
    return (*np.split(normalized, [train, train + validation]), mean, std)


@torch.inference_mode()
def evaluate(model, test, args):
    model.eval()
    one_step = []
    for x, y in WindowBatches(test, args.window, 2 * args.batch_size):
        one_step.append((model(x) - y).cpu())
    one_step = torch.cat(one_step).double().square().mean().item()
    pred = rollout(model, test[:, : args.window], args.horizon).cpu().double()
    actual = test[:, args.window : args.window + args.horizon].cpu().double()
    sq = (pred - actual).square()
    if not np.isfinite(one_step) or not torch.isfinite(sq).all():
        raise FloatingPointError("Non-finite predictions. No evaluation path has been dropped.")
    valid = valid_prefix(sq, args.threshold)
    return {
        "one_step_mse": one_step,
        "rollout_rmse": sq.mean().sqrt().item(),
        "valid_steps": valid.float().mean().item(),
        "valid_through_horizon": (valid == args.horizon).float().mean().item(),
        "max_abs_zscore": pred.abs().max().item(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "xpu", "mps", "auto"], default="auto")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--output-dir", type=Path, default=Path("results/lorenz"))
    opts = parser.parse_args(argv)
    args = parse_args(
        [
            "--models",
            *LEARNED,
            "--seeds",
            *map(str, opts.seeds),
            "--device",
            opts.device,
            "--window",
            "8",
            "--hidden",
            "64",
            "--layers",
            "1",
            "--heads",
            "4",
            "--epochs",
            "16",
            "--trajectories",
            "192",
            "--test-trajectories",
            "128",
            "--steps",
            "96",
            "--horizon",
            "50",
            "--batch-size",
            "512",
            "--lr",
            "0.002",
            "--dropout",
            "0.05",
        ]
    )
    root = opts.output_dir
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    cfg = {
        k: v
        for k, v in vars(args).items()
        if k not in ("k", "output_dir", "show", "no_plots", "quiet")
    }
    cfg.update(
        system="lorenz63",
        dt=DT,
        stride=STRIDE,
        transient_steps=BURN,
        features=3,
        python=platform.python_version(),
        torch=str(torch.__version__),
        device_name=_device_name(args.device),
    )
    (root / "settings.json").write_text(
        json.dumps(cfg, default=str, indent=2) + "\n", encoding="utf-8"
    )
    scores, history, transforms = [], [], []
    for seed in args.seeds:
        x, y, z, mean, std = make_data(seed)
        transforms.append(
            {
                "seed": seed,
                **{f"mean_{i}": m for i, m in enumerate(mean)},
                **{f"std_{i}": s for i, s in enumerate(std)},
            }
        )
        train, val, test = (
            torch.as_tensor(arr, dtype=torch.float32, device=args.device) for arr in (x, y, z)
        )
        for name in args.models:
            torch.manual_seed(seed)
            model = build_backbone(
                name, args.window, args.hidden, args.layers, args.heads, args.dropout, 3
            ).to(args.device)
            batches, check, opt, schedule = training_components(model, train, val, args, seed)
            losses, values = train_model(
                model,
                batches,
                check,
                nn.MSELoss(),
                opt,
                schedule,
                args.epochs,
                args.device,
                quiet=True,
            )
            result = evaluate(model, test, args)
            print(f"Lorenz-63 | seed {seed} | {name}: {result['rollout_rmse']:.5f}", flush=True)
            key = {"seed": seed, "model": name}
            history.extend(
                {**key, "epoch": i, "train_loss": loss, "val_loss": value}
                for i, (loss, value) in enumerate(zip(losses, values, strict=True), 1)
            )
            scores.append(
                {
                    **key,
                    "parameters": sum(p.numel() for p in model.parameters()),
                    "best_epoch": int(np.argmin(values)) + 1,
                    **result,
                }
            )
            torch.save(
                {
                    "model": name,
                    "seed": seed,
                    "state_dict": model.state_dict(),
                    "mean": mean.tolist(),
                    "std": std.tolist(),
                },
                root / f"{name}-{seed}.pt",
            )
        _write_csv(root / "normalization.csv", transforms)
        _write_csv(root / "history.csv", history)
        _write_csv(root / "metrics.csv", scores)


if __name__ == "__main__":
    main()
