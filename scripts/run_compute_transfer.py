"""Train simulated or recorded tasks with matched capacity and synchronized training caps."""

import argparse
import gc
import json
import math
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from standard_map.cli import resolve_device
from standard_map.compute import projection_macs, synchronize
from standard_map.data import SYSTEMS, make_splits
from standard_map.evaluation import evaluate
from standard_map.experiment import _device_name, _write_csv, training_components
from standard_map.models import CircularModel, build_backbone, encode, match_width
from standard_map.training import validation_epochs

from .checkpoints import collect_jobs
from .held_out_systems import data
from .observed_data import STATIONS, fingerprints, standardized
from .observed_policy import TABLE, frozen, source_runs
from .run_lorenz import evaluate as score_euclidean
from .run_lorenz import make_data
from .run_scaling import LEARNED
from .run_timed import select_snapshots
from .transfer_protocol import CASES, EPOCHS, LIMITS, METRICS, PARAMETERS, REPEATS, schedule

MODEL = {"window": 8, "hidden": 64, "layers": 2, "heads": 2, "dropout": 0.05}
TRAIN = {"window": 8, "lr": 0.002, "batch_size": 512, "threshold": 0.3, "horizon": 50}
SIZES = (153, 39, 128)
STEPS = 96
LSTM_EVAL = "xpu-single-channel-min-batch-512"


def prepare(task, seed, device):
    system, k, _, features = (STATIONS if task in STATIONS else CASES)[task]
    if system in SYSTEMS:
        x, y, z = make_splits(k, sum(SIZES[:2]), SIZES[2], STEPS, seed, system=system)
    elif system == "lorenz63":
        x, y, z, _, _ = make_data(seed)
    elif task in STATIONS:
        x, y, z = standardized(task)
    else:
        x, y, z, _, _ = data(system, seed)
    train, val, test = (torch.as_tensor(a, dtype=torch.float32) for a in (x, y, z))
    if system in SYSTEMS:
        train, val = encode(train), encode(val)
    shapes = [(n, STEPS, features) for n in SIZES]
    if system in SYSTEMS:
        shapes[2] = (SIZES[2], STEPS, 2)
    if [a.shape for a in (train, val, test)] != shapes:
        raise ValueError(f"Unexpected split or features at {task}")
    return tuple(t.to(device) for t in (train, val, test))


def model_specs(name, features, target):
    width = match_width(name, target, MODEL, features=features)
    cfg = {**MODEL, "features": features, "hidden": width}
    with torch.device("meta"):
        network = build_backbone(name, **cfg)
    metadata = {
        "features": features,
        "hidden": width if name != "linear" else "",
        "parameters": sum(p.numel() for p in network.parameters() if p.requires_grad),
        "projection_macs": projection_macs(
            name, cfg["window"], width, cfg["layers"], features=features
        ),
    }
    return cfg, metadata


def setup(name, config, train, val, args, seed):
    torch.manual_seed(seed)
    model = build_backbone(name, **config).to(args.device)
    batches, checks, opt, scheduler = training_components(model, train, val, args, seed)
    epochs = validation_epochs(model, batches, checks, nn.MSELoss(), opt, scheduler, args.device)
    return model, epochs, len(batches)


def fit(name, config, arrays, seed, torus, args):
    train, val, test = arrays
    # Release objects from the previous job outside the timed region. Persistent
    # data tensors stay on device, and every fit still receives its own warm-up.
    memory = (
        getattr(torch, args.device.type).memory if args.device.type in ("xpu", "cuda") else None
    )
    if memory is not None:
        gc.collect()
        memory.empty_cache()
    synchronize(args.device)
    start = time.perf_counter()
    warm, stream, _ = setup(name, config, train, val, args, seed)
    next(stream)
    synchronize(args.device)
    del warm, stream
    model, stream, batches = setup(name, config, train, val, args, seed)
    if memory is not None:
        memory.reset_peak_memory_stats(args.device)
    selected, history = select_snapshots(stream, args.limits, args.epochs, args.device)
    peak = memory.max_memory_allocated(args.device) / 2**20 if memory else ""
    cache = {}
    for entry, weights in selected.values():
        best = entry["best_epoch"]
        if best in cache:
            continue
        model.load_state_dict(weights)
        if torus:
            result = evaluate(
                CircularModel(model),
                test,
                args.window,
                args.horizon,
                args.batch_size * 2,
                args.device,
                args.threshold,
            )[0]
        else:
            result = score_euclidean(model, test, args)
        cache[best] = {metric: result[metric] for metric in METRICS}
        if not all(math.isfinite(value) for value in cache[best].values()):
            raise FloatingPointError(f"Non-finite score for {name} at seed {seed}")
    synchronize(args.device)
    total = time.perf_counter() - start
    values = []
    for budget in args.budgets:
        entry = selected[budget][0] if budget in selected else None
        completed = entry["epochs"] if entry else 0
        best = entry["best_epoch"] if entry else None
        values.append(
            {
                "status": "ok" if entry else "no_epoch",
                "epochs": completed,
                "updates": completed * batches,
                "elapsed": entry["elapsed"] if entry else "",
                "first_epoch_s": history[0]["elapsed"],
                "next_epoch_s": history[completed]["elapsed"] if budget.endswith("s") else "",
                "best_epoch": best or "",
                "val_loss": history[best - 1]["val_loss"] if best else "",
                "job_seconds": total,
                "path_peak_mib": peak,
                **(cache[best] if best else dict.fromkeys(METRICS, "")),
            }
        )
    return values, history


def collect(args, task, seed, position, jobs, specs):
    name = f"{task}-{seed}"
    file = args.output_dir / f"{name}.csv"
    records = [
        [
            {
                "task": task,
                "seed": seed,
                "task_position": position,
                "model": model,
                "position": i,
                "budget": budget,
                **specs[model][1],
            }
            for budget in args.budgets
        ]
        for i, model in enumerate(jobs, 1)
    ]
    arrays = None if file.exists() else prepare(task, seed, args.device)

    def run(i):
        model = jobs[i - 1]
        config, metadata = specs[model]
        torus = task in CASES and CASES[task][0] in SYSTEMS
        values, history = fit(model, config, arrays, seed, torus, args)
        trace = args.output_dir / "history" / f"{name}-{model}.csv"
        _write_csv(trace, history)
        cost = metadata["projection_macs"] * SIZES[0] * (STEPS - args.window) / 1e9
        return [
            {**key, **r, "train_forward_gmacs": cost * r["epochs"]}
            for key, r in zip(records[i - 1], values, strict=True)
        ]

    return collect_jobs(file, records, run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "xpu", "cuda", "mps"], default="auto")
    parser.add_argument("--models", nargs="+", choices=LEARNED, default=LEARNED)
    parser.add_argument("--observed", action="store_true", help="Use the three recorded stations")
    parser.add_argument("--tasks", nargs="+", choices=[*CASES, *STATIONS])
    parser.add_argument("--limits", nargs="+", type=float, default=list(LIMITS))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--parameter-budget", type=int, default=PARAMETERS)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument(
        "--repeat-index", type=int, help="Run only this one-based repeat in a fresh process"
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    observed = vars(args).pop("observed")
    cases = STATIONS if observed else CASES
    args.tasks = args.tasks or list(cases)
    if not set(args.tasks).issubset(cases):
        parser.error("Select only simulated tasks, or use --observed with station tasks.")
    args.output_dir = args.output_dir or Path(
        "results/observed" if observed else "results/compute-transfer"
    )
    repeat_index = vars(args).pop("repeat_index")
    if repeat_index is not None and not 1 <= repeat_index <= args.repeats:
        parser.error("Repeat index must be between 1 and --repeats")
    if min(args.parameter_budget, args.repeats, args.epochs) < 1 or args.repeats > REPEATS:
        parser.error(f"Use positive sizes, with at most {REPEATS} repeats")
    if any(len(set(z)) != len(z) for z in (args.tasks, args.models)):
        parser.error("Duplicate task or model")
    if sorted(set(args.limits)) != args.limits or not all(
        0 < v < math.inf and float(f"{v:g}") == v for v in args.limits
    ):
        parser.error("Use finite increasing positive time limits with <= 6 significant digits")
    args.budgets = [*(f"{x:g}s" for x in args.limits), f"{args.epochs}ep"]
    args.device = resolve_device(args.device)
    torch.set_num_threads(4)
    vars(args).update(TRAIN)
    station_info = {}
    if observed:
        station_info["station_files"] = fingerprints()
        table = args.output_dir / "plan" / "shortlist.csv"
        if table.is_file():
            station_info["station_shortlist"] = frozen(source_runs(), table=table)
        elif table.resolve() == TABLE.resolve():
            parser.error(
                "Freeze candidates with python -m scripts.observed_policy before this run."
            )
    config = {
        **vars(args),
        "model": MODEL,
        "cases": cases,
        **station_info,
        "splits": SIZES,
        "steps": STEPS,
        "device_name": _device_name(args.device),
        "torch": str(torch.__version__),
        "torch_disable_native_jit": os.getenv("TORCH_DISABLE_NATIVE_JIT", "0"),
        "threads": torch.get_num_threads(),
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
    (args.output_dir / "history").mkdir(exist_ok=True, parents=True)
    settings = args.output_dir / "settings.json"
    if "lstm" in args.models and any(cases[t][3] == 1 for t in args.tasks):
        old = json.loads(settings.read_text(encoding="utf-8")) if settings.exists() else {}
        if not old or "univariate_lstm_eval" in old:
            config["univariate_lstm_eval"] = LSTM_EVAL
        elif any(
            not (args.output_dir / f"{task}-{seed}.csv").is_file()
            for task, seed, _, _ in schedule(args.tasks, args.models, args.repeats)
            if cases[task][3] == 1
        ):
            parser.error("Cannot mix legacy and corrected LSTM scores. Use a new --output-dir.")
    text = json.dumps(config, default=str, indent=2) + "\n"
    if settings.is_file() and settings.read_text(encoding="utf-8") != text:
        parser.error("Configuration changed. Use a different --output-dir.")
    if not settings.exists():
        settings.write_text(text, encoding="utf-8")
    specs = {
        f: {name: model_specs(name, f, args.parameter_budget) for name in args.models}
        for f in sorted({cases[task][3] for task in args.tasks})
    }
    count = 0
    for task, seed, position, jobs in schedule(args.tasks, args.models, args.repeats):
        if repeat_index is not None and seed - cases[task][2] + 1 != repeat_index:
            continue
        rows = collect(args, task, seed, position, jobs, specs[cases[task][3]])
        count += len(rows)
    print(f"Recorded {count} attempts in {count // len(args.budgets)} training runs.")


if __name__ == "__main__":
    main()
