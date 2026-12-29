"""Fit the ten predictors on the three systems specified in docs/validation-protocol.md."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from standard_map.compute import projection_macs, synchronize
from standard_map.experiment import _device_name, _write_csv, training_components
from standard_map.models import build_backbone
from standard_map.report import read_rows
from standard_map.training import train_model

from .held_out_systems import SEEDS, data
from .run_lorenz import evaluate
from .run_scaling import LEARNED
from .shortlist import plans

CONFIG = dict(
    window=8,
    hidden=64,
    layers=1,
    heads=4,
    dropout=0.05,
    epochs=16,
    batch_size=512,
    lr=0.002,
    horizon=50,
    threshold=0.3,
)


def architecture(name, features, args):
    return build_backbone(
        name, args.window, args.hidden, args.layers, args.heads, args.dropout, features
    ).to(args.device)


def fit(name, args, seed, train, val):
    features = train.shape[-1]
    torch.manual_seed(seed)
    model = architecture(name, features, args)
    batches, check, opt, schedule = training_components(model, train, val, args, seed)
    synchronize(args.device)
    start = time.perf_counter()
    losses, values = train_model(
        model, batches, check, nn.MSELoss(), opt, schedule, args.epochs, args.device, quiet=True
    )
    synchronize(args.device)
    done = time.perf_counter()
    result = evaluate(model, val, args)
    synchronize(args.device)
    seconds = time.perf_counter() - done
    macs = projection_macs(name, args.window, args.hidden, args.layers, features=features)
    history = [
        {"model": name, "epoch": i, "train_loss": loss, "val_loss": value}
        for i, (loss, value) in enumerate(zip(losses, values, strict=True), 1)
    ]
    validation = {
        "model": name,
        "features": features,
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_epoch": int(np.argmin(values)) + 1,
        "val_loss": min(values),
        "val_rollout_rmse": result["rollout_rmse"],
        "updates": len(batches) * args.epochs,
        "projection_macs": macs,
        "train_forward_gmacs": macs
        * len(train)
        * (train.shape[1] - args.window)
        * args.epochs
        / 1e9,
        "train_seconds": done - start,
        "validation_seconds": seconds,
    }
    return model, validation, history


def run_one(folder, args, system, seed):
    folder.mkdir(exist_ok=True, parents=True)
    output = folder / "metrics.csv"
    if output.exists():
        existing = read_rows(output)
        if len(existing) == len(LEARNED) and {r["model"] for r in existing} == set(LEARNED):
            print(f"Already completed {system} seed {seed}", flush=True)
            return
    x, y, z, mean, std = data(system, seed)
    train, val = (torch.as_tensor(a, dtype=torch.float32, device=args.device) for a in (x, y))
    _write_csv(
        folder / "normalization.csv",
        [
            {"feature": i, "mean": m, "std": s}
            for i, (m, s) in enumerate(zip(mean, std, strict=True))
        ],
    )
    validation, history = {}, []
    for name in np.random.default_rng(seed + 4802).permutation(LEARNED).tolist():
        model, row, records = fit(name, args, seed, train, val)
        validation[name] = row
        history.extend(records)
        torch.save(model.state_dict(), folder / f"{name}.pt")
        del model
    _write_csv(folder / "history.csv", history)
    _write_csv(folder / "validation.csv", list(validation.values()))
    _write_csv(folder / "plans.csv", plans(validation))
    # No test targets passed to the training loop or to the candidate selector.
    test = torch.as_tensor(z, dtype=torch.float32, device=args.device)
    scores = []
    for name, row in validation.items():
        model = architecture(name, test.shape[-1], args)
        model.load_state_dict(
            torch.load(folder / f"{name}.pt", map_location=args.device, weights_only=True)
        )
        scores.append({"system": system, "seed": seed, **row, **evaluate(model, test, args)})
    _write_csv(output, scores)
    print(f"Scored {system} seed {seed} after freezing all candidate sets", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/prospective"))
    parser.add_argument("--systems", nargs="+", choices=list(SEEDS), default=list(SEEDS))
    opts = parser.parse_args(argv)
    torch.set_num_threads(4)
    args = argparse.Namespace(**CONFIG, device=torch.device("cpu"))
    settings = {
        **CONFIG,
        "device": str(args.device),
        "device_name": _device_name(args.device),
        "threads": torch.get_num_threads(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seeds": SEEDS,
        "models": LEARNED,
        "train": 153,
        "validation": 39,
        "test": 128,
        "steps": 96,
    }
    opts.output_dir.mkdir(exist_ok=True, parents=True)
    metadata = opts.output_dir / "protocol.json"
    text = json.dumps(settings, indent=2) + "\n"
    if metadata.exists() and metadata.read_text(encoding="utf-8") != text:
        parser.error("Existing results were generated under a different protocol")
    metadata.write_text(text, encoding="utf-8")
    for repeat in range(16):
        for system in opts.systems:
            seed = SEEDS[system][repeat]
            run_one(opts.output_dir / f"{system}-{seed}", args, system, seed)


if __name__ == "__main__":
    main()
