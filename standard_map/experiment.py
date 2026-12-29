"""Paired experiments. Every model sees the same splits, prefixes and epoch shuffles."""

import csv
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .compute import synchronize, training_work
from .data import make_splits
from .evaluation import evaluate, finite_time_lyapunov
from .models import CircularModel, build_model, encode, match_width
from .training import WindowBatches, best_validation_epoch, selection_rounds, train_model


def _write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def summarize(rows: list[dict]) -> list[dict]:
    """Mean and population standard deviation over paired seeds, not over time steps."""
    result = []
    for name in dict.fromkeys(row["model"] for row in rows):
        runs = [row for row in rows if row["model"] == name]
        stats = {"model": name, "runs": len(runs), "parameters": runs[0]["parameters"]}
        for key in ("projection_macs", "train_windows", "updates", "train_forward_gmacs"):
            if key in runs[0]:
                stats[key] = runs[0][key]
        for key in (
            "one_step_mse",
            "rollout_rmse",
            "rollout_rmse_i",
            "rollout_rmse_theta",
            "valid_steps",
            "valid_through_horizon",
            "train_seconds",
        ):
            values = [run[key] for run in runs]
            stats[f"{key}_mean"] = float(np.mean(values))
            stats[f"{key}_std"] = float(np.std(values))
        result.append(stats)
    return result


def training_components(model, train, validation, args, seed):
    # A new, independent shuffle generator prevents architecture or model order
    # from changing which samples appear in each batch.
    batches = WindowBatches(train, args.window, args.batch_size, shuffle_seed=seed)
    val_batches = WindowBatches(validation, args.window, args.batch_size * 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
    return batches, val_batches, optimizer, scheduler


def _fit(model, train, validation, args, seed):
    batches, val_batches, optimizer, scheduler = training_components(
        model, train, validation, args, seed
    )
    checkpoints = dict.fromkeys(args.checkpoint_epochs)
    elapsed = {}

    def record_time(epoch):
        if epoch in checkpoints or epoch == args.epochs:
            synchronize(args.device)
            elapsed[epoch] = time.perf_counter() - start

    synchronize(args.device)
    start = time.perf_counter()
    losses, val_losses = train_model(
        model.backbone,
        batches,
        val_batches,
        nn.MSELoss(),
        optimizer,
        scheduler,
        args.epochs,
        args.device,
        quiet=args.quiet,
        selection_interval=args.selection_interval,
        checkpoints=checkpoints,
        on_epoch=record_time if checkpoints else None,
    )
    synchronize(args.device)
    duration = time.perf_counter() - start
    history = [
        {"epoch": epoch, "train_loss": loss, "val_loss": val}
        for epoch, (loss, val) in enumerate(zip(losses, val_losses, strict=True), 1)
    ]
    if checkpoints:
        for entry in history:
            entry["checkpoint_seconds"] = elapsed.get(entry["epoch"])
    best = best_validation_epoch(val_losses, args.selection_interval)
    return history, best, duration, checkpoints, len(batches)


def _score(model, test, args):
    return evaluate(
        model, test, args.window, args.horizon, args.batch_size * 2, args.device, args.threshold
    )


def _budget_scores(model, validation, test, args, checkpoints, trace, batches, final_scores):
    """Only evaluate earlier checkpoints once fitting and all model selection have ended."""
    losses = [row["val_loss"] for row in trace]
    final_validation = _score(model, validation, args)[0]
    for limit in [*checkpoints, args.epochs]:
        if limit == args.epochs:
            scores = final_scores
            selected_val = final_validation
        else:
            model.backbone.load_state_dict(checkpoints[limit])
            selected_val = _score(model, validation, args)[0]
            scores = _score(model, test, args)[0]
        best = best_validation_epoch(losses[:limit], args.selection_interval)
        yield {
            "epochs": limit,
            "updates": limit * batches,
            "selection_rounds": len(selection_rounds(limit, args.selection_interval)),
            "train_seconds": trace[limit - 1]["checkpoint_seconds"],
            "best_epoch": best,
            "val_loss": losses[best - 1],
            "val_rollout_rmse": selected_val["rollout_rmse"],
            **scores,
        }


def _device_name(device):
    if device.type == "xpu":
        return torch.xpu.get_device_name(device)
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() if device.type == "cpu" else str(device)


def run(args) -> list[dict]:
    """Train, test and write reusable tables and optional figures."""
    torch.set_num_threads(args.threads)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "train_count": int(args.trajectories * 0.8) * args.train_multiplier,
        "validation_count": args.trajectories - int(args.trajectories * 0.8),
        "device_name": _device_name(args.device),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    (out / "config.json").write_text(
        json.dumps(config, default=str, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Device {args.device} | {config['device_name']} | torch {torch.__version__}", flush=True)
    rows, history, curves, trajectories = [], [], [], []
    budget_rows = []
    sample = {}
    defaults = {
        "window": args.window,
        "hidden": args.hidden,
        "layers": args.layers,
        "heads": args.heads,
        "dropout": args.dropout,
        "observation": args.observation,
    }
    configs = {}
    for name in args.models:
        width = (
            match_width(name, args.parameter_budget, defaults)
            if args.parameter_budget
            else args.hidden
        )
        configs[name] = {**defaults, "hidden": width}
    for seed in args.seeds:
        splits = make_splits(
            args.k,
            args.trajectories,
            args.test_trajectories,
            args.steps,
            seed,
            system=args.system,
            train_multiplier=args.train_multiplier,
        )
        start = args.window - 1
        segment = splits[2][:, start : start + args.horizon + 1]
        ftle = finite_time_lyapunov(
            segment[:, :-1, 1], args.k, system=args.system, next_actions=segment[:, 1:, 0]
        )
        train, validation, test = (torch.as_tensor(part, dtype=torch.float32) for part in splits)
        if seed == args.seeds[0]:
            sample["truth"] = test[0, : args.window + args.horizon].numpy()
            if not args.no_plots:
                sample["training"] = train[: min(len(train), 256), : min(args.steps, 512)].numpy()
        raw_validation = validation.to(args.device) if args.checkpoint_epochs else None
        train, validation = encode(train).to(args.device), encode(validation).to(args.device)
        test = test.to(args.device)
        print(
            f"Seed {seed} | train / validation / test trajectories {len(train)} / {len(validation)} / {len(test)}"
        )
        for name in args.models:
            model_config = configs[name]
            print(f"  {name}", flush=True)
            torch.manual_seed(seed)
            model = build_model(name, **model_config).to(args.device)
            identity = {"model": name, "seed": seed}
            work = training_work(name, config, model_config["hidden"])
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            best_epoch, duration = None, 0.0
            checkpoints = {}
            if isinstance(model, CircularModel):
                trace, best_epoch, duration, checkpoints, batches = _fit(
                    model, train, validation, args, seed
                )
                history.extend({**identity, **point} for point in trace)
                if args.save_models:
                    torch.save(
                        {"model": name, "config": model_config, "state_dict": model.state_dict()},
                        out / f"{name}-{seed}.pt",
                    )
            scores, by_step, prediction, by_trajectory = _score(model, test, args)
            if checkpoints:
                for point in _budget_scores(
                    model, raw_validation, test, args, checkpoints, trace, batches, scores
                ):
                    budget_rows.append(
                        {
                            **identity,
                            "parameters": parameters,
                            "hidden": model_config["hidden"] if name != "linear" else None,
                            **training_work(name, config, model_config["hidden"], point["epochs"]),
                            **point,
                        }
                    )
            trajectories.extend(
                {
                    **identity,
                    "trajectory": i,
                    "ftle": float(rate),
                    "rmse": by_trajectory["rmse"][i],
                    "valid_steps": by_trajectory["valid_steps"][i],
                }
                for i, rate in enumerate(ftle)
            )
            rows.append(
                {
                    **identity,
                    "parameters": parameters,
                    "hidden": model_config["hidden"] if parameters and name != "linear" else None,
                    "best_epoch": best_epoch,
                    "train_seconds": duration,
                    **work,
                    **scores,
                }
            )
            curves.extend(
                {**identity, "step": step, "rmse": float(error)}
                for step, error in enumerate(by_step, 1)
            )
            if seed == args.seeds[0]:
                sample[name] = prediction
            print(
                f"    one-step MSE {scores['one_step_mse']:.6g} | "
                f"{args.horizon}-step RMSE {scores['rollout_rmse']:.6g} | "
                f"train {duration:.2f}s | {work['updates']} updates | "
                f"{work['train_forward_gmacs']:.4g} forward GMAC",
                flush=True,
            )

        _write_csv(out / "metrics.csv", rows)
        _write_csv(out / "budgets.csv", budget_rows)
        _write_csv(out / "history.csv", history)
        _write_csv(out / "horizon.csv", curves)
        _write_csv(out / "trajectories.csv", trajectories)
        _write_csv(out / "summary.csv", summarize(rows))
    if not args.no_plots:
        from .plots import plot_results

        np.savez_compressed(out / "example.npz", **sample)
        plot_results(args, summarize(rows), history, curves, sample)
    print(f"Results saved to {out.resolve()}")
    return rows
