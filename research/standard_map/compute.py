"""Synchronized device benchmarks for the same predictors used in experiments."""

import math
import time

import numpy as np
import torch
from torch import nn

from .models import CONTROLS, FEATURES, build_model, encode


def synchronize(device):
    if device.type in ("cuda", "xpu"):
        getattr(torch, device.type).synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def projection_macs(
    name: str, window: int, hidden: int, layers: int, *, features: int = FEATURES
) -> int:
    """Dense, convolution and attention MACs per sample. Excludes nonlinear and pointwise ops."""
    w, h, f = window, hidden, features
    if f < 1:
        raise ValueError("Feature count must be positive")
    if name in CONTROLS:
        return 0
    if name == "linear":
        return w * f * f
    if name == "mlp":
        return w * f * h + h * h + f * h
    if name == "kan":
        return 9 * (w * f + f) * h  # Eight basis projections plus the base projection.
    if name == "transformer":
        encoder = 12 * w * h * h + 2 * w * w * h
        return w * f * h + layers * encoder + 2 * h * h + 2 * f * h
    if name == "ssm":
        projections = w * h * (4 * h + 16)  # Two input branches, delta/B/C, output.
        convolution = 3 * (w + 2) * h
        return w * f * h + layers * (projections + convolution) + f * h
    inputs = f + (layers - 1) * h
    recurrent = inputs + layers * h
    if name in ("gru", "lstm", "ltc"):
        # LTC uses two substeps. The other cells use three/four pairs of gate projections.
        per_step = {"gru": 3, "lstm": 4, "ltc": 2}[name] * recurrent * h
    elif name == "cfc":
        per_step = (recurrent + layers * 3 * h) * h
    elif name == "mingru":
        per_step = 2 * inputs * h
    else:
        raise ValueError(name)
    return w * per_step + f * h


def training_work(name: str, config: dict, hidden: int, epochs: int | None = None) -> dict:
    """Count actual training examples, including a short final batch, per run or checkpoint."""
    width = int(hidden)
    window = config["window"]
    rounds = config["epochs"] if epochs is None else epochs
    macs = projection_macs(name, window, width, config["layers"])
    count = config.get("train_count")
    if count is None:  # Early benchmark configs predate the explicit split sizes.
        count = int(0.8 * config["trajectories"]) * config.get("train_multiplier", 1)
    samples = count * (config["steps"] - window) if name not in CONTROLS else 0
    return {
        "projection_macs": macs,
        "train_windows": samples * rounds,
        "updates": math.ceil(samples / config["batch_size"]) * rounds,
        "train_forward_gmacs": macs * samples * rounds / 1e9,
    }


def measure(operation, device, repeats=51, warmup=10):
    """Time one call at a time, including dispatch and waiting for completion."""
    for _ in range(warmup):
        operation()
    synchronize(device)
    memory = getattr(torch, device.type).memory if device.type in ("xpu", "cuda") else None
    if memory:
        memory.reset_peak_memory_stats(device)
    elapsed = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        operation()
        synchronize(device)
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "p50_ms": float(np.median(elapsed)),
        "p90_ms": float(np.percentile(elapsed, 90)),
        "mean_ms": float(np.mean(elapsed)),
        "peak_mib": memory.max_memory_allocated(device) / 2**20 if memory else None,
    }


def measure_updates(model, sample, device, repeats, warmup):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    batch = encode(sample).to(device)
    x, y = batch[:, :-1], batch[:, -1]

    def update():
        optimizer.zero_grad(set_to_none=True)
        nn.functional.mse_loss(model.backbone(x), y).backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    return measure(update, device, repeats, warmup)


def benchmark_model(name, config, sample, device, repeats=51, warmup=10, train_batches=None):
    """Benchmark resident inputs. Every measured operation uses the actual model."""
    model = build_model(name, **config).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    macs = projection_macs(name, config["window"], config["hidden"], config["layers"])
    common = {"model": name, "parameters": parameters, "projection_macs": macs}
    results = []
    model.eval()
    with torch.inference_mode():
        for size in (1, 128):
            history = sample[:size, :-1].to(device)
            stats = measure(lambda history=history: model(history), device, repeats, warmup)
            results.append({**common, "operation": "predict", "batch": len(history), **stats})
        del history
    if parameters:
        initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        for size in train_batches or [len(sample)]:
            if not 1 <= size <= len(sample):
                raise ValueError("Training batch does not fit the available sample")
            model.load_state_dict(initial)
            stats = measure_updates(model, sample[:size], device, repeats, warmup)
            results.append({**common, "operation": "train", "batch": size, **stats})
    for row in results:
        row["samples_per_second"] = 1000 * row["batch"] / row["mean_ms"]
    return results
