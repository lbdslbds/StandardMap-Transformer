"""Choose a separate window and rate per training deadline on disjoint calibration seeds."""

import argparse
import json
import math
import os
import platform
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from standard_map.cli import resolve_device
from standard_map.compute import projection_macs, synchronize
from standard_map.experiment import _device_name, _write_csv
from standard_map.report import read_rows

from .checkpoints import collect_jobs
from .records import grouped
from .run_preferences import (
    FIXED,
    RATES,
    SCORES,
    TARGETS,
    WINDOWS,
    aligned_views,
    jobs_for,
    prepare_data,
)
from .run_scaling import LEARNED, STRENGTHS
from .run_timed import LIMITS, measure_case

CALIBRATION = tuple(range(1301, 1305))
EVALUATION = tuple(range(1311, 1327))
RESULTS = ("elapsed", "best_epoch", "val_loss", *SCORES)


def make_plan(rows):
    """Select on validation only. Missing even one calibration seed excludes a candidate."""
    plan = []
    for (k, model, budget), grid in sorted(grouped(rows, ("k", "model", "budget")).items()):
        options = []
        expected = {r["seed"] for r in grid}
        for (window, lr), scores in grouped(grid, ("window", "lr")).items():
            if len(scores) != len(expected) or {r["seed"] for r in scores} != expected:
                raise ValueError("Incomplete calibration attempt records")
            if all(r["status"] == "ok" for r in scores):
                options.append(
                    (
                        fmean(float(r["rollout_rmse"]) for r in scores),
                        int(scores[0]["projection_macs"]),
                        int(window),
                        float(lr),
                    )
                )
        if options:
            error, _, window, rate = min(options)
        else:
            error, (window, rate) = "", FIXED
        plan.append(
            {
                "k": k,
                "model": model,
                "budget": budget,
                "window": str(window),
                "lr": str(rate),
                "candidates": str(len(options)),
                "validation_rmse": str(error),
            }
        )
    return plan


def scheduled_jobs(k, models, limits, plan):
    """Collapse equal settings and take every needed snapshot from the same trajectory."""
    jobs = defaultdict(set)
    if plan is None:
        for job in jobs_for(k, models):
            jobs[job].update(limits)
    else:
        for name in models:
            jobs[name, *FIXED].update(limits)
        for choice in plan:
            if float(choice["k"]) == k:
                job = choice["model"], int(choice["window"]), float(choice["lr"])
                jobs[job].add(float(choice["budget"][:-1]))
    return [(job, sorted(caps)) for job, caps in sorted(jobs.items())]


def run_job(arrays, seed, device, job, caps):
    name, window, lr = job
    cfg = argparse.Namespace(
        window=window,
        lr=lr,
        hidden=64,
        layers=1,
        heads=4,
        dropout=0.05,
        device=device,
        epochs=None,
        batch_size=512,
        horizon=50,
        threshold=0.3,
    )
    views = tuple(aligned_views(a, window) for a in arrays)
    macs = projection_macs(name, window, 64, 1)
    synchronize(device)
    start = time.perf_counter()
    scores, history = measure_case(name, seed, *views, cfg, caps)
    synchronize(device)
    total = time.perf_counter() - start
    lookup = {r["budget"]: r for r in scores}
    for limit in caps:
        budget = f"{limit:g}s"
        score = lookup.get(budget, {})
        n = score.get("epochs", 0)
        # Include the time of the first over-budget epoch. It cannot affect the result.
        yield {
            "model": name,
            "window": window,
            "lr": lr,
            "budget": budget,
            "status": "ok" if score else "no_epoch",
            "epochs": n,
            "updates": score.get("updates", 0),
            "projection_macs": macs,
            "train_forward_gmacs": macs * 153 * TARGETS * n / 1e9,
            **{field: score.get(field, "") for field in RESULTS},
            "first_epoch_s": history[0]["elapsed"],
            "next_epoch_s": history[n]["elapsed"],
            "job_seconds": total,
        }


def collect_block(args, phase, k, seed, jobs):
    path = args.output_dir / f"{phase}-k{k}-s{seed}.csv"
    expected = [
        [
            {
                "k": k,
                "seed": seed,
                "position": pos,
                "model": name,
                "window": w,
                "lr": lr,
                "budget": f"{cap:g}s",
            }
            for cap in caps
        ]
        for pos, ((name, w, lr), caps) in enumerate(jobs, 1)
    ]
    arrays = None if path.exists() else prepare_data(k, seed, args.device, phase == "calibration")

    def run(pos):
        return [
            {"k": k, "seed": seed, "position": pos, **r}
            for r in run_job(arrays, seed, args.device, *jobs[pos - 1])
        ]

    return collect_jobs(path, expected, run)


def run_phase(args, plan=None):
    phase = "calibration" if plan is None else "test"
    records = []
    for seed in args.calibration_seeds if plan is None else args.test_seeds:
        rng = np.random.default_rng(seed + 12937)
        for k in rng.permutation(args.k).tolist():
            jobs = scheduled_jobs(k, args.models, args.limits, plan)
            rng.shuffle(jobs)
            records.extend(collect_block(args, phase, k, seed, jobs))
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "xpu", "cuda", "mps", "auto"], default="auto")
    parser.add_argument("--models", nargs="+", choices=LEARNED, default=LEARNED)
    parser.add_argument("--k", type=float, nargs="+", default=STRENGTHS)
    parser.add_argument("--limits", type=float, nargs="+", default=list(LIMITS))
    parser.add_argument("--calibration-seeds", type=int, nargs="+", default=CALIBRATION)
    parser.add_argument("--test-seeds", type=int, nargs="+", default=EVALUATION)
    parser.add_argument("--output-dir", type=Path, default=Path("results/timed-search"))
    args = parser.parse_args(argv)
    limits = args.limits
    if sorted(set(limits)) != limits or not all(
        0 < t < math.inf and float(f"{t:g}") == t for t in limits
    ):
        parser.error("Use finite, positive, increasing limits with at most six significant digits")
    seeds = (*args.calibration_seeds, *args.test_seeds)
    if len(seeds) != len(set(seeds)) or min(seeds) < 0:
        parser.error("Use disjoint nonnegative training and calibration seeds")
    if not np.isfinite(args.k).all() or any(len(z) != len(set(z)) for z in (args.models, args.k)):
        parser.error("Use unique models and finite, unique K")
    args.device = resolve_device(args.device)
    torch.set_num_threads(4)
    args.output_dir.mkdir(exist_ok=True, parents=True)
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
    settings = args.output_dir / "settings.json"
    text = json.dumps(cfg, default=str, indent=2) + "\n"
    if settings.exists() and settings.read_text(encoding="utf-8") != text:
        parser.error("Settings changed, use a different --output-dir")
    if not settings.exists():
        settings.write_text(text, encoding="utf-8")
    plan = make_plan(run_phase(args))
    frozen = args.output_dir / "plan.csv"
    if frozen.exists() and read_rows(frozen) != plan:
        raise ValueError("Frozen plan conflicts with calibration")
    if not frozen.exists():
        _write_csv(frozen, plan)
    print(f"Frozen {len(plan)} time-specific choices. Testing on fresh seeds.", flush=True)
    tests = run_phase(args, plan)
    print(f"Finished {len(tests)} distinct test snapshots.")


if __name__ == "__main__":
    main()
