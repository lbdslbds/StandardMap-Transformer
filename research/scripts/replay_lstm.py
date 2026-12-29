"""Recover recorded univariate LSTM checkpoints and audit XPU rollout scores against CPU.

Only needed for the original, pre-guard experiment. Do not rerun timers or select
new epochs. Keep the original experiment files intact, including incorrect scores.
"""

import argparse
import json
import math
import os
from copy import deepcopy
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from standard_map.experiment import training_components
from standard_map.models import build_backbone
from standard_map.report import read_rows
from standard_map.training import validation_epochs

from .observed_data import STATIONS
from .records import grouped
from .run_compute_transfer import LSTM_EVAL, TRAIN, model_specs, prepare, score_euclidean
from .transfer_protocol import BUDGETS, CASES, METRICS, PARAMETERS, REPEATS

TASKS = {"mackey_glass": CASES["mackey_glass"], **STATIONS}
SUBDIR = "lstm-replay"


def check(condition, detail):
    if not condition:
        raise ValueError(f"LSTM replay mismatch: {detail}")


class OriginalInference(nn.Module):
    """Use the original recurrent module with the original batch size for diagnosis."""

    def __init__(self, model):
        super().__init__()
        self.rnn = model.rnn
        self.head = model.head

    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1])


def backbone():
    config, _ = model_specs("lstm", 1, PARAMETERS)
    return build_backbone("lstm", **config)


def restore(train, val, seed, records):
    """Replay exactly the recorded optimization path, including the original validation batches."""
    args = SimpleNamespace(**TRAIN, device=train.device)

    def start():
        torch.manual_seed(seed)
        model = OriginalInference(backbone()).to(train.device)
        batches, checks, opt, scheduler = training_components(model, train, val, args, seed)
        stream = validation_epochs(
            model, batches, checks, nn.MSELoss(), opt, scheduler, train.device
        )
        return model, stream

    warm, stream = start()
    next(stream)
    torch.xpu.synchronize()
    del warm, stream
    net, stream = start()
    wanted = {int(r["best_epoch"]) for r in records}
    stop = max(int(r["epochs"]) for r in records)
    states, losses = {}, []
    for epoch, train_loss, val_loss, _, _ in islice(stream, stop):
        losses.append((train_loss, val_loss))
        if epoch in wanted:
            states[epoch] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    return states, losses


def check_trace(records, history, losses):
    """Reject changed optimization trajectories or changed validation decisions."""
    check(len(losses) == max(int(r["epochs"]) for r in records) <= len(history), "length")
    differences = []
    for i, (train, val) in enumerate(losses):
        expected = history[i]
        check(int(expected["epochs"]) == i + 1, i)
        delta = []
        for field, value in (("train_loss", train), ("val_loss", val)):
            old = float(expected[field])
            check(math.isclose(value, old, rel_tol=2e-6, abs_tol=1e-10), (i + 1, field, value, old))
            delta.append(abs(value - old))
        differences.append(delta)
    for row in records:
        best = min(range(int(row["epochs"])), key=lambda i: losses[i][1]) + 1
        check(best == int(row["best_epoch"]), ("selected epoch", row["budget"], best))
    return {
        "epochs_replayed": len(losses),
        "max_train_loss_delta": max(d[0] for d in differences),
        "max_val_loss_delta": max(d[1] for d in differences),
    }


@torch.inference_mode()
def score(states, test):
    args = SimpleNamespace(**TRAIN)
    cpu = backbone().eval()
    corrected = deepcopy(cpu).to(test.device)
    original = OriginalInference(corrected).eval()
    first = test[:, : args.window]
    result = {}
    for epoch, state in states.items():
        cpu.load_state_dict(state)
        corrected.load_state_dict(state)
        old = score_euclidean(original, test, args)
        new = score_euclidean(corrected, test, args)
        ref = score_euclidean(cpu, test.cpu(), args)
        baseline = cpu(first.cpu())
        check(old["one_step_mse"] == new["one_step_mse"], ("single step changed", epoch))
        result[epoch] = {
            **{
                f"{k}_{m}": s[m]
                for k, s in (("native", old), ("guarded", new), ("cpu", ref))
                for m in METRICS
            },
            "native_first_max_error": (original(first).cpu() - baseline).abs().max().item(),
            "guarded_first_max_error": (corrected(first).cpu() - baseline).abs().max().item(),
        }
    return result


def validate_scores(row, scores):
    check(all(math.isfinite(v) and v >= 0 for v in scores.values()), "invalid metrics")
    for metric in METRICS:
        check(
            math.isclose(
                scores["native_" + metric], float(row[metric]), rel_tol=1e-5, abs_tol=1e-9
            ),
            (row["task"], row["seed"], row["budget"], "original", metric, scores, row[metric]),
        )
    check(scores["guarded_one_step_mse"] == scores["native_one_step_mse"], "single step")
    check(scores["guarded_first_max_error"] < 1e-4, ("first step", scores))
    for metric in ("one_step_mse", "rollout_rmse"):
        check(
            math.isclose(
                scores["guarded_" + metric], scores["cpu_" + metric], rel_tol=2e-4, abs_tol=1e-6
            ),
            (row["task"], row["seed"], row["budget"], "cpu", metric, scores),
        )
    check(
        abs(scores["guarded_valid_steps"] - scores["cpu_valid_steps"]) <= 1 / 128,
        ("CPU valid length", scores),
    )


def inputs(root, task, seed):
    key = f"{task}-{seed}"
    records = [r for r in read_rows(root / f"{key}.csv") if r["model"] == "lstm"]
    check([r["budget"] for r in records] == list(BUDGETS), key)
    check(
        all(r["features"] == "1" and r["hidden"] == "39" and r["status"] == "ok" for r in records),
        key,
    )
    return records, read_rows(root / "history" / f"{key}-lstm.csv")


def recover(root, task, seed):
    path = root / SUBDIR / f"{task}-{seed}.pt"
    if path.is_file():
        return
    records, history = inputs(root, task, seed)
    train, val, test = prepare(task, seed, torch.device("xpu"))
    states, losses = restore(train, val, seed, records)
    check_trace(records, history, losses)
    scores = score(states, test)
    for row in records:
        validate_scores(row, scores[int(row["best_epoch"])])
    path.parent.mkdir(exist_ok=True)
    temp = path.with_suffix(".partial")
    torch.save(dict(task=task, seed=seed, states=states, losses=losses, scores=scores), temp)
    temp.replace(path)
    print(
        f"Replayed {task}-{seed}, {len(losses)} epochs, {len(states)} distinct checkpoints.",
        flush=True,
    )


@torch.inference_mode()
def validate_bundle(root, task, seed, entries):
    """Read a replay from disk, recompute all CPU reference metrics and check every epoch."""
    key = f"{task}-{seed}"
    bundle = torch.load(root / SUBDIR / f"{key}.pt", map_location="cpu", weights_only=True)
    check(bundle["task"] == task and bundle["seed"] == seed, key)
    records, history = inputs(root, task, seed)
    check([{k: r[k] for k in ref} for ref, r in zip(records, entries, strict=True)] == records, key)
    diagnostics = check_trace(records, history, bundle["losses"])
    wanted = {int(r["best_epoch"]) for r in records}
    check(set(bundle["states"]) == set(bundle["scores"]) == wanted, key)
    model = backbone().eval()
    _, val, test = prepare(task, seed, torch.device("cpu"))
    windows = val.unfold(1, TRAIN["window"] + 1, 1).transpose(-1, -2).flatten(0, 1)
    check(windows.shape == (3432, 9, 1), key)
    validation = {}
    for epoch, state in bundle["states"].items():
        model.load_state_dict(state)
        scores = bundle["scores"][epoch]
        prediction = model(windows[:, :-1])
        validation[epoch] = (prediction - windows[:, -1]).double().square().mean().item()
        cpu = score_euclidean(model, test, SimpleNamespace(**TRAIN))
        for field in METRICS:
            reference = scores["cpu_" + field]
            tolerance = 1 / len(test) if field == "valid_steps" else 1e-6
            check(
                math.isclose(reference, cpu[field], rel_tol=2e-4, abs_tol=tolerance),
                (key, epoch, field, reference, cpu[field]),
            )
    for r in entries:
        scores = bundle["scores"][int(r["best_epoch"])]
        loss = validation[int(r["best_epoch"])]
        check(
            math.isclose(loss, float(r["val_loss"]), rel_tol=2e-5, abs_tol=1e-9),
            (key, "CPU validation", loss, r["val_loss"]),
        )
        validate_scores(r, scores)
        yield {
            **{f: r[f] for f in ("task", "seed", "model", "budget", "best_epoch")},
            "recorded_val_loss": r["val_loss"],
            "cpu_val_loss": loss,
            **diagnostics,
            **{f"recorded_{m}": r[m] for m in METRICS},
            **scores,
        }


def apply_replays(root, raw):
    """Only replace the two affected rollout fields, preserving single-step tests and times."""
    config = json.loads((root / "settings.json").read_text(encoding="utf-8"))
    version = config.get("univariate_lstm_eval")
    check(version in (None, LSTM_EVAL), "unrecognized evaluator")
    for r in raw:
        r["rollout_source"] = "direct"
    if version == LSTM_EVAL:
        return []
    selected = [r for r in raw if r["model"] == "lstm" and r["features"] == "1"]
    trials = grouped(selected, ("task", "seed"))
    expected = {
        (task, str(start + i))
        for task, (_, _, start, _) in TASKS.items()
        if task in config["tasks"]
        for i in range(REPEATS)
    }
    check(trials.keys() == expected, "incomplete set of affected jobs")
    audit = []
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 4))
        for (task, seed), records in sorted(trials.items()):
            rows = list(validate_bundle(root, task, int(seed), records))
            for entry, scores in zip(records, rows, strict=True):
                for field in ("rollout_rmse", "valid_steps"):
                    entry[field] = str(scores["guarded_" + field])
                entry["rollout_source"] = "replay"
            audit.extend(rows)
    finally:
        torch.set_num_threads(threads)
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    args = parser.parse_args(argv)
    if not 1 <= args.repeats <= REPEATS:
        parser.error("Invalid repeat count")
    torch.set_num_threads(4)
    for task in args.tasks:
        root = Path("results/observed" if task in STATIONS else "results/compute-transfer")
        config = json.loads((root / "settings.json").read_text(encoding="utf-8"))
        check("univariate_lstm_eval" not in config, "This run already uses the new evaluator.")
        check(config["torch"] == str(torch.__version__) and config["device"] == "xpu", "torch")
        check(
            config["torch_disable_native_jit"] == os.getenv("TORCH_DISABLE_NATIVE_JIT", "0"), "JIT"
        )
        check(config["device_name"] == torch.xpu.get_device_name(0), "device")
        start = TASKS[task][2]
        for seed in range(start, start + args.repeats):
            recover(root, task, seed)


if __name__ == "__main__":
    main()
