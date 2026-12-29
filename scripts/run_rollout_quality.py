"""Check accuracy and sensitivity using the same weights and inputs as the CPU/XPU timers."""

import argparse
import json
from pathlib import Path

import torch

from standard_map.cli import resolve_device
from standard_map.data import make_splits
from standard_map.evaluation import circular_error, rollout, valid_prefix
from standard_map.experiment import _device_name, _write_csv
from standard_map.models import CONTROLS, build_model
from standard_map.report import read_rows
from standard_map.retest import load_predictor

from .checkpoints import collect_jobs
from .records import grouped
from .run_profiles import profile_configs
from .run_rollout_cost import HORIZONS, TRIALS, weight_spec
from .stats import pareto_front, summarize

DEVICES = ("cpu", "xpu")
KEY = ("size", "model", "horizon")
SCORES = (
    "cpu_rmse",
    "xpu_rmse",
    "cpu_valid_steps",
    "xpu_valid_steps",
    "between_devices",
    "first_step_gap",
    "cpu_batch_gap",
    "xpu_batch_gap",
    "single_between_devices",
)


def paired_metrics(truth, predictions):
    """Score float32 trajectories in float64 on CPU to retain small device differences."""
    cpu, single_cpu = predictions["cpu"]
    xpu, single_xpu = predictions["xpu"]
    if any(x.shape != truth.shape for x in (cpu, xpu)) or any(
        x.shape != truth[:1].shape for x in (single_cpu, single_xpu)
    ):
        raise ValueError("Unpaired predictions")

    def squared(a, b):
        return circular_error(a.double(), b.double()).square()

    def rms(values):
        return values.mean().sqrt().item()

    error_cpu = squared(cpu, truth)
    error_xpu = squared(xpu, truth)
    difference = squared(cpu, xpu)
    return {
        "cpu_rmse": rms(error_cpu),
        "xpu_rmse": rms(error_xpu),
        "cpu_valid_steps": valid_prefix(error_cpu, 0.3).double().mean().item(),
        "xpu_valid_steps": valid_prefix(error_xpu, 0.3).double().mean().item(),
        "between_devices": rms(difference),
        "first_step_gap": rms(difference[:, 0]),
        "cpu_batch_gap": rms(squared(cpu[:1], single_cpu)),
        "xpu_batch_gap": rms(squared(xpu[:1], single_xpu)),
        "single_between_devices": rms(squared(single_cpu, single_xpu)),
    }


def replay_trial(root, output, trial, specs, timers):
    seed = 40000 + trial
    # The simulator uses the same initial states regardless of the requested path length.
    states = torch.tensor(make_splits(1.5, 2, 128, 8 + max(HORIZONS), seed)[2], dtype=torch.float32)
    inputs = states[:, :8].contiguous()
    reference = torch.tensor(make_splits(1.5, 2, 128, 8, seed)[2], dtype=torch.float32)
    torch.testing.assert_close(inputs, reference, rtol=0, atol=0)
    expected = []
    for size, name, _ in specs:
        _, weight = weight_spec(root, size, trial)
        expected.append(
            [
                {
                    "size": size,
                    "model": name,
                    "trial": trial,
                    "seed": seed,
                    "weight_seed": "" if name in CONTROLS else weight,
                    "horizon": h,
                }
                for h in HORIZONS
            ]
        )

    def run(position):
        size, name, cfg = specs[position - 1]
        folder, weight = weight_spec(root, size, trial)
        predicted = {}
        for device in DEVICES:
            if name in CONTROLS:
                model = build_model(name, **cfg).to(device)
            else:
                model = load_predictor(folder / f"{name}-{weight}.pt", device)
            params = sum(p.numel() for p in model.parameters())
            for horizon in HORIZONS:
                for batch in (1, 128):
                    key = (size, name, str(horizon), device, str(trial), str(batch))
                    (record,) = timers[key]
                    if (
                        int(record["parameters"]) != params
                        or int(record["input_seed"]) != seed
                        or record["weight_seed"] != str(expected[position - 1][0]["weight_seed"])
                    ):
                        raise ValueError(f"Different model or initial conditions at {key}")
            predicted[device] = [
                rollout(model, inputs[:b].to(device), max(HORIZONS)).cpu() for b in (128, 1)
            ]
            del model
        rows = []
        for identity in expected[position - 1]:
            h = identity["horizon"]
            prefix = {d: [a[:, :h] for a in runs] for d, runs in predicted.items()}
            metrics = paired_metrics(states[:, 8 : 8 + h], prefix)
            rows.append({**identity, **metrics})
        return rows

    return collect_jobs(output / f"trial-{trial}.csv", expected, run)


def join_times(raw, times):
    measured = grouped([r for r in times if r["batch"] == "128"], (*KEY, "device"))
    summary = summarize(raw, KEY, SCORES)
    for row in summary:
        if row["runs"] != len(TRIALS):
            raise ValueError("Incomplete set of timing trials")
        for device in DEVICES:
            (timing,) = measured.pop((*(row[k] for k in KEY), device))
            row[f"{device}_ms"] = float(timing["p50_ms"])
    if measured:
        raise ValueError("Some timing rows were not matched to a replay")
    for batch in grouped(summary, ("size", "horizon")).values():
        for device in DEVICES:
            for metric, sign in (("rmse", 1), ("valid_steps", -1)):
                pairs = [
                    {"time": r[f"{device}_ms"], "loss": sign * r[f"{device}_{metric}_mean"]}
                    for r in batch
                ]
                flags = pareto_front(pairs, "time", "loss")
                for row, flag in zip(batch, flags, strict=True):
                    row[f"{device}_{metric}_frontier"] = flag
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/rollout-quality"))
    parser.add_argument("--export-dir", type=Path, default=Path("docs/results"))
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    timer_root = args.input_dir / "rollout-cost"
    settings = (timer_root / "settings.json").read_text(encoding="utf-8")
    cfg = json.loads(settings)
    devices = {d: _device_name(resolve_device(d)) for d in DEVICES}
    if cfg["devices"] != devices or cfg["torch"] != str(torch.__version__) or cfg["threads"] != 4:
        raise ValueError("Use the same devices, threads and PyTorch build as the timings")
    args.output_dir.mkdir(exist_ok=True, parents=True)
    stamp = args.output_dir / "settings.json"
    if stamp.exists() and stamp.read_text(encoding="utf-8") != settings:
        parser.error("Use a new output directory after changing timing settings")
    stamp.write_text(settings, encoding="utf-8")
    timers = grouped(
        read_rows(timer_root / "rollout_cost_trials.csv"), (*KEY, "device", "trial", "batch")
    )
    specs = list(profile_configs())
    raw = []
    for trial in TRIALS:
        raw.extend(replay_trial(args.input_dir, args.output_dir, trial, specs, timers))
    summary = join_times(raw, read_rows(timer_root / "rollout_cost.csv"))
    for out in (args.output_dir, args.export_dir):
        out.mkdir(exist_ok=True, parents=True)
        _write_csv(out / "rollout_quality_seeds.csv", raw)
        _write_csv(out / "rollout_quality.csv", summary)
    print(f"Verified {len(summary)} paired CPU/XPU forecast comparisons.")


if __name__ == "__main__":
    main()
