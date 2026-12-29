"""Measure latency, throughput, and peak tensor allocation on one device at a time."""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import torch

from standard_map.cli import resolve_device
from standard_map.compute import benchmark_model
from standard_map.data import generate_standard_map_data
from standard_map.experiment import _device_name, _write_csv
from standard_map.models import CONTROLS, MODEL_NAMES, match_width

from .run_scaling import BUDGETS


def profile_configs():
    base = dict(window=8, hidden=64, layers=1, heads=4, dropout=0.05)
    for name in MODEL_NAMES:
        yield "width64", name, base
        if name in CONTROLS or name == "linear":
            continue
        for budget in BUDGETS:
            cfg = {**base, "layers": 2, "heads": 2}
            cfg["hidden"] = match_width(name, budget, cfg)
            yield f"p{budget}", name, cfg


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "xpu", "cuda", "auto", "mps"], default="auto")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=51)
    parser.add_argument("--train-batches", type=int, nargs="+", default=[512, 2244])
    parser.add_argument("--output-dir", type=Path, default=Path("results/profiles"))
    args = parser.parse_args(argv)
    if min(args.trials, args.warmup, args.repeats) < 1:
        parser.error("Use positive trial, warmup and repetition counts")
    if min(args.train_batches) < 1 or len(set(args.train_batches)) != len(args.train_batches):
        parser.error("Use distinct, positive training batch sizes")
    torch.set_num_threads(4)
    device = resolve_device(args.device)
    configs = list(profile_configs())
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    description = {
        **vars(args),
        "device": str(device),
        "device_name": _device_name(device),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "threads": 4,
    }
    (out / "profile.json").write_text(
        json.dumps(description, default=str, indent=2) + "\n", encoding="utf-8"
    )
    rows = []
    for trial in range(1, args.trials + 1):
        seed = 700 + trial
        sample = torch.as_tensor(
            generate_standard_map_data(1.5, max(128, *args.train_batches), 9, seed),
            dtype=torch.float32,
        )
        order = np.random.default_rng(seed).permutation(len(configs))
        for idx in order:
            size, name, cfg = configs[idx]
            torch.manual_seed(seed)
            stats = benchmark_model(
                name, cfg, sample, device, args.repeats, args.warmup, args.train_batches
            )
            rows.extend(
                {
                    "trial": trial,
                    "size": size,
                    "hidden": cfg["hidden"] if name not in (*CONTROLS, "linear") else None,
                    "layers": cfg["layers"],
                    "heads": cfg["heads"],
                    **s,
                }
                for s in stats
            )
            print(f"{trial} {size} {name} | single input {stats[0]['p50_ms']:.3f} ms", flush=True)
        _write_csv(out / "profiles.csv", rows)


if __name__ == "__main__":
    main()
