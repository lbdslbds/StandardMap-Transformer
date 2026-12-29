"""Train every learned predictor under the same wall-clock caps and a fixed-epoch control."""

import argparse
import json
import math
import platform
import time
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np
import torch
from torch import nn

from standard_map.cli import parse_args
from standard_map.compute import synchronize, training_work
from standard_map.data import make_splits
from standard_map.evaluation import evaluate
from standard_map.experiment import _device_name, _write_csv, training_components
from standard_map.models import build_model, encode, match_width
from standard_map.report import read_rows
from standard_map.training import validation_epochs

from .run_scaling import LEARNED, STRENGTHS

SEEDS = tuple(range(601, 617))
LIMITS = (2.0, 4.0, 8.0)


def select_snapshots(stream, limits, epochs, device, clock=time.perf_counter):
    """Keep only complete rounds of training, validation and checkpoint selection."""
    selected, trace = {}, []
    synchronize(device)
    start = clock()
    for epoch, loss, val_loss, best_epoch, weights in stream:
        synchronize(device)
        elapsed = clock() - start
        entry = {
            "epochs": epoch,
            "elapsed": elapsed,
            "train_loss": loss,
            "val_loss": val_loss,
            "best_epoch": best_epoch,
        }
        trace.append(entry)
        for limit in limits:
            if elapsed <= limit:
                selected[f"{limit:g}s"] = (entry, weights)
        if epoch == epochs:
            selected[f"{epochs}ep"] = (entry, weights)
        if elapsed > limits[-1] and (epochs is None or epoch >= epochs):
            break
    return selected, trace


def setup(name, seed, train, validation, args):
    torch.manual_seed(seed)
    model = build_model(name, args.window, args.hidden, args.layers, args.heads, args.dropout).to(
        args.device
    )
    batches, val_batches, optimizer, scheduler = training_components(
        model, train, validation, args, seed
    )
    stream = validation_epochs(
        model.backbone, batches, val_batches, nn.MSELoss(), optimizer, scheduler, args.device
    )
    return model, stream, len(batches)


def warm_up(name, seed, train, validation, args):
    # Throw away the network, optimizer and RNG stream used for warmup.
    _, stream, _ = setup(name, seed, train, validation, args)
    next(stream)
    synchronize(args.device)


def measure_case(name, seed, train, validation, test, args, limits):
    warm_up(name, seed, train, validation, args)
    model, stream, batches = setup(name, seed, train, validation, args)
    selected, trace = select_snapshots(stream, limits, args.epochs, args.device)
    # Scoring only starts after all the time caps and the epoch control have been recorded.
    rows, cache = [], {}
    for budget, (entry, weights) in selected.items():
        best = entry["best_epoch"]
        if best not in cache:
            model.backbone.load_state_dict(weights)
            cache[best] = evaluate(
                model,
                test,
                args.window,
                args.horizon,
                args.batch_size * 2,
                args.device,
                args.threshold,
            )[0]
        rows.append(
            {
                "budget": budget,
                "epochs": entry["epochs"],
                "updates": batches * entry["epochs"],
                "elapsed": entry["elapsed"],
                "best_epoch": best,
                "val_loss": trace[best - 1]["val_loss"],
                **cache[best],
            }
        )
    return rows, trace


def planned_cases(args):
    """Reproducible block randomization also when resuming a partially completed run."""
    for seed in args.seeds:
        rng = np.random.default_rng(seed + 1337)
        for k in rng.permutation(args.k).tolist():
            yield seed, k, rng.permutation(args.models).tolist()


def timed_summary(rows, models, budgets, seeds, metadata):
    """Compare exactly the same completed seeds. Keep empty budgets visible."""
    result = []
    for budget in budgets:
        trials = [row for row in rows if row["budget"] == budget]
        seen = {model: {r["seed"] for r in trials if r["model"] == model} for model in models}
        common = set.intersection(*seen.values())
        if sum(map(len, seen.values())) != len(trials):
            raise ValueError(f"Unexpected or duplicated observations for {budget}")
        for name in models:
            selected = [r for r in trials if r["model"] == name and r["seed"] in common]
            values = {
                "budget": budget,
                "model": name,
                "attempts": len(seeds),
                "available": len(seen[name]),
                "paired": len(common),
                **metadata[name],
            }
            for key in (
                "rollout_rmse",
                "valid_steps",
                "one_step_mse",
                "epochs",
                "updates",
                "elapsed",
                "train_windows",
                "train_forward_gmacs",
            ):
                numbers = [float(r[key]) for r in selected]
                values[key + "_mean"] = fmean(numbers) if numbers else None
                if key == "rollout_rmse":
                    values[key + "_std"] = pstdev(numbers) if numbers else None
            result.append(values)
    return result


def model_settings(args):
    """Resolve widths and costs before any timed work or random initialization."""
    options, metadata = {}, {}
    for name in args.models:
        cfg = {
            key: getattr(args, key) for key in ("window", "hidden", "layers", "heads", "dropout")
        }
        if args.parameter_budget:
            cfg["hidden"] = match_width(name, args.parameter_budget, cfg)
        with torch.device("meta"):
            model = build_model(name, **cfg)
        options[name] = argparse.Namespace(**{**vars(args), "hidden": cfg["hidden"]})
        metadata[name] = {
            "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "hidden": cfg["hidden"] if name != "linear" else None,
            "projection_macs": training_work(name, vars(args), cfg["hidden"])["projection_macs"],
        }
    return options, metadata


def write_summary(root, args, limits, options, metadata):
    budgets = [*(f"{t:g}s" for t in limits), f"{args.epochs}ep"]
    summary = []
    for k in args.k:
        records = []
        for seed in args.seeds:
            for row in read_rows(root / f"k-{k}-s{seed}" / "scores.csv"):
                if float(row["k"]) != k or int(row["seed"]) != seed:
                    raise ValueError("Incorrect timing run metadata")
                name, n = row["model"], int(row["epochs"])
                work = training_work(name, vars(args), options[name].hidden, n)
                if work["updates"] != int(row["updates"]):
                    raise ValueError("Batch count does not match timing record")
                records.append({**row, **work})
        scores = timed_summary(records, args.models, budgets, args.seeds, metadata)
        summary.extend({"k": k, **row} for row in scores)
    _write_csv(root / "summary.csv", summary)
    print(f"Paired timing results saved to {root / 'summary.csv'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "xpu", "cuda", "mps", "auto"], default="auto")
    parser.add_argument("--models", nargs="+", choices=LEARNED, default=LEARNED)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--k", nargs="+", type=float, default=STRENGTHS)
    parser.add_argument("--limits", type=float, nargs="+", default=list(LIMITS))
    parser.add_argument("--output-dir", type=Path, default=Path("results/timed"))
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--hidden", type=int, default=64)
    size.add_argument("--parameter-budget", type=int, help="Match the nearest available model size")
    defaults = {
        "layers": 1,
        "heads": 4,
        "window": 8,
        "trajectories": 192,
        "train-multiplier": 1,
        "test-trajectories": 128,
        "steps": 96,
        "horizon": 50,
        "epochs": 16,
        "batch-size": 512,
        "lr": 0.002,
        "dropout": 0.05,
    }
    for flag, default in defaults.items():
        parser.add_argument("--" + flag, type=type(default), default=default)
    options = parser.parse_args(argv)
    limits = options.limits
    if sorted(set(limits)) != limits or not all(
        0 < limit < math.inf and float(f"{limit:g}") == limit for limit in limits
    ):
        parser.error("Use increasing positive finite limits with at most six significant digits")
    flags = [
        "--models",
        *options.models,
        "--device",
        options.device,
        "--k",
        *map(str, options.k),
        "--seeds",
        *map(str, options.seeds),
        "--no-plots",
    ]
    if options.parameter_budget is None:
        flags.extend(["--hidden", str(options.hidden)])
    else:
        flags.extend(["--parameter-budget", str(options.parameter_budget)])
    for flag in defaults:
        flags.extend(["--" + flag, str(getattr(options, flag.replace("-", "_")))])
    args = parse_args(flags)
    per_model, metadata_by_model = model_settings(args)
    torch.set_num_threads(args.threads)
    root = options.output_dir
    root.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "output_dir": root,
        "limits": limits,
        "device_name": _device_name(args.device),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
    }
    metadata = root / "timing.json"
    description = json.dumps(config, indent=2, default=str) + "\n"
    if metadata.exists() and metadata.read_text(encoding="utf-8") != description:
        parser.error("The output folder has different settings. Use another --output-dir.")
    metadata.write_text(description, encoding="utf-8")
    for seed, k, order in planned_cases(args):
        case = root / f"k-{k}-s{seed}"
        case.mkdir(exist_ok=True)
        scores = case / "scores.csv"
        control = f"{args.epochs}ep"
        if scores.exists() and {
            r["model"] for r in read_rows(scores) if r["budget"] == control
        } == set(args.models):
            print(f"Already finished: {case.name}", flush=True)
            continue
        data = make_splits(
            k,
            args.trajectories,
            args.test_trajectories,
            args.steps,
            seed,
            train_multiplier=args.train_multiplier,
        )
        train, val, test = (torch.as_tensor(a, dtype=torch.float32) for a in data)
        train, val = encode(train).to(args.device), encode(val).to(args.device)
        test = test.to(args.device)
        results, history = [], []
        for pos, name in enumerate(order, 1):
            identity = {"k": k, "seed": seed, "model": name, "position": pos}
            rows, trace = measure_case(name, seed, train, val, test, per_model[name], limits)
            results.extend({**identity, **row} for row in rows)
            history.extend({**identity, **point} for point in trace)
            print(
                f"{case.name} {name} | "
                + " ".join(f"{r['budget']}={r['epochs']} epochs" for r in rows),
                flush=True,
            )
        _write_csv(case / "history.csv", history)
        _write_csv(scores.with_suffix(".partial"), results)
        scores.with_suffix(".partial").replace(scores)
    write_summary(root, args, limits, per_model, metadata_by_model)


if __name__ == "__main__":
    main()
