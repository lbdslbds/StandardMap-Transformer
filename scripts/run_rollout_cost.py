"""Measure a complete 50 or 500 step forecast with synchronization only at the end."""

import argparse
import json
import platform
from itertools import product
from pathlib import Path

import numpy as np
import torch

from standard_map.cli import resolve_device
from standard_map.compute import measure, projection_macs
from standard_map.data import make_splits
from standard_map.evaluation import rollout
from standard_map.experiment import _device_name, _write_csv
from standard_map.models import CONTROLS, build_model
from standard_map.report import read_rows
from standard_map.retest import load_predictor

from .records import grouped
from .run_profiles import profile_configs

BATCHES = (1, 128)
HORIZONS = (50, 500)
TRIALS = (1, 2, 3)


def weight_spec(root, size, trial):
    if size == "width64":
        return root / "main" / "k-1.5-full", 100 + trial
    seed = 500 + trial
    block = root / "scaling" / f"k-1.5-{size}-x1-s{seed}"
    run = (block / "completed.txt").read_text(encoding="utf-8").strip()
    return block / run, seed


def timings(model, sample, batch, horizon, device, repeats):
    initial = sample[:batch].contiguous().to(device)
    if initial.shape != (batch, 8, 2):
        raise ValueError("Timing requires exactly eight complete input states")
    # The timer sees one long call. No synchronization or host copies inside the rollout.
    result = measure(lambda: rollout(model, initial, horizon), device, repeats, warmup=1)
    return {
        "batch": batch,
        "horizon": horizon,
        "p50_ms": result["p50_ms"],
        "mean_ms": result["mean_ms"],
        "paths_per_second": 1000 * batch / result["mean_ms"],
        "peak_mib": result["peak_mib"],
    }


def measure_group(root, device, spec, sample, trial, rng):
    size, name, cfg = spec
    folder, seed = weight_spec(root, size, trial)
    if name in CONTROLS:
        model = build_model(name, **cfg).eval().to(device)
    else:
        model = load_predictor(folder / f"{name}-{seed}.pt", device)
    settings = {
        "device": device.type,
        "trial": trial,
        "size": size,
        "model": name,
        "weight_seed": None if name in CONTROLS else seed,
        "input_seed": 40000 + trial,
        "parameters": sum(p.numel() for p in model.parameters()),
        "projection_macs": projection_macs(name, 8, cfg["hidden"], cfg["layers"]),
    }
    tasks = list(product(BATCHES, HORIZONS))
    rng.shuffle(tasks)
    return [{**settings, **timings(model, sample, b, h, device, repeats=3)} for b, h in tasks]


def reduce_trials(raw):
    summary = []
    for key, batch in grouped(raw, ("device", "size", "model", "batch", "horizon")).items():
        if len(batch) != 3 or sorted(int(r["trial"]) for r in batch) != list(TRIALS):
            raise ValueError(f"Missing or duplicated timing trial for {key}")
        values = [float(r["p50_ms"]) for r in batch]
        rates = [float(r["paths_per_second"]) for r in batch]
        peaks = [float(r["peak_mib"]) for r in batch if r["peak_mib"]]
        if not np.isfinite(values + rates + peaks).all() or min(values + rates) <= 0:
            raise ValueError(f"Invalid timing for {key}")
        device, size, name, count, steps = key
        if (device == "xpu" and len(peaks) != 3) or (device == "cpu" and peaks):
            raise ValueError(f"Unexpected peak memory for {key}")
        (params,) = {int(r["parameters"]) for r in batch}
        (macs,) = {int(r["projection_macs"]) for r in batch}
        summary.append(
            {
                "device": device,
                "size": size,
                "model": name,
                "batch": count,
                "horizon": steps,
                "parameters": params,
                "batch_forward_gmacs": macs * int(count) * int(steps) / 1e9,
                "p50_ms": np.median(values),
                "min_trial_ms": min(values),
                "max_trial_ms": max(values),
                "paths_per_second": np.median(rates),
                "peak_mib": max(peaks) if peaks else None,
            }
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--devices", nargs="+", choices=["cpu", "cuda", "xpu", "mps"], default=["cpu"]
    )
    parser.add_argument("--input-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rollout-cost"))
    parser.add_argument("--export-dir", type=Path)
    args = parser.parse_args(argv)
    if len(set(args.devices)) != len(args.devices):
        parser.error("Devices must be distinct")
    torch.set_num_threads(4)
    devices = [resolve_device(d) for d in args.devices]
    jobs = list(product(devices, profile_configs()))
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "devices": {d.type: _device_name(d) for d in devices},
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "input_dir": str(args.input_dir),
        "batches": BATCHES,
        "horizons": HORIZONS,
        "threads": 4,
        "warmup": 1,
        "repeats": 3,
        "trials": TRIALS,
    }
    metadata = root / "settings.json"
    text = json.dumps(cfg, indent=2) + "\n"
    if metadata.exists() and metadata.read_text(encoding="utf-8") != text:
        parser.error("Timing settings differ, use a fresh folder")
    metadata.write_text(text, encoding="utf-8")
    raw = []
    for trial in TRIALS:
        path = root / f"trial-{trial}.csv"
        if not path.exists():
            test = make_splits(1.5, 2, max(BATCHES), 8, 40000 + trial)[2]
            sample = torch.as_tensor(test, dtype=torch.float32)
            rng = np.random.default_rng(41000 + trial)
            order = rng.permutation(len(jobs))
            rows = []
            for pos, idx in enumerate(order, 1):
                device, spec = jobs[idx]
                group = measure_group(args.input_dir, device, spec, sample, trial, rng)
                rows.extend({"position": pos, **r} for r in group)
                print(
                    f"Rollout trial {trial}, {pos}/{len(jobs)} | {device} {spec[0]} {spec[1]}",
                    flush=True,
                )
            tmp = path.with_suffix(".partial")
            _write_csv(tmp, rows)
            tmp.replace(path)
        block = read_rows(path)
        if len(block) != len(jobs) * len(BATCHES) * len(HORIZONS):
            raise ValueError(f"Incomplete trial {path}")
        raw.extend(block)
    summary = reduce_trials(raw)
    for output in (root, args.export_dir):
        if output:
            output.mkdir(exist_ok=True, parents=True)
            _write_csv(output / "rollout_cost_trials.csv", raw)
            _write_csv(output / "rollout_cost.csv", summary)
    print(f"Verified {len(summary)} forecast timing conditions")


if __name__ == "__main__":
    main()
