"""Reproduce the capacity × data × training duration study, with restartable single-seed jobs."""

import argparse
import json
import random
from itertools import product
from pathlib import Path

from standard_map.cli import parse_args
from standard_map.experiment import run
from standard_map.models import CONTROLS, MODEL_NAMES
from standard_map.report import read_rows

# Exact parameter counts of the two-layer, two-head Transformers of widths 26 and 94.
BUDGETS = (18698, 233782)
STRENGTHS = (1.5, 0.2, 5.0)
SEEDS = tuple(range(501, 507))
LEARNED = tuple(m for m in MODEL_NAMES if m not in CONTROLS)
BATCH_SIZE = 2244  # 6 full batches on 153 trajectories, 48 on 1,224.
# Both paths stop at 768 updates. Shared epochs and update counts answer different questions.
EPOCHS = {1: (2, 8, 16, 32, 64, 128), 8: (2, 4, 8, 16)}
SHARED_EPOCHS = tuple(sorted(set(EPOCHS[1]) & set(EPOCHS[8])))
MATCHED_EPOCHS = tuple((e, e * 8) for e in EPOCHS[8] if e * 8 in EPOCHS[1])


def settings(k, seed, budget, factor, device, models):
    # Linear regression has no scalable hidden dimension. Run it only once per dataset.
    names = [m for m in models if m != "linear" or budget == BUDGETS[0]]
    if not names:
        return None
    *snapshots, last = EPOCHS[factor]
    flags = [
        "--models",
        *names,
        "--k",
        str(k),
        "--seeds",
        str(seed),
        "--device",
        device,
        "--layers",
        "2",
        "--heads",
        "2",
        "--window",
        "8",
        "--parameter-budget",
        str(budget),
        "--trajectories",
        "192",
        "--train-multiplier",
        str(factor),
        "--test-trajectories",
        "128",
        "--steps",
        "96",
        "--horizon",
        "50",
        "--batch-size",
        str(BATCH_SIZE),
        "--selection-interval",
        str(8 // factor),  # 48 optimizer steps for both training sets.
        "--lr",
        "0.002",
        "--dropout",
        "0.05",
        "--quiet",
        "--save-models",
        "--no-plots",
        "--epochs",
        str(last),
        "--checkpoint-epochs",
        *map(str, snapshots),
    ]
    args = parse_args(flags)
    args.k = args.k[0]
    args.observation = args.observation[0]
    return args


def run_case(root, args):
    """A completed case is immutable. Resume interrupted cases in a fresh attempt folder."""
    key = f"k-{args.k}-p{args.parameter_budget}-x{args.train_multiplier}-s{args.seeds[0]}"
    case = root / key
    case.mkdir(parents=True, exist_ok=True)
    marker = case / "completed.txt"
    if marker.exists():
        folder = case / marker.read_text(encoding="utf-8").strip()
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        for field, value in vars(args).items():
            if field not in ("output_dir", "device") and config[field] != value:
                raise ValueError(f"{case} has a different {field}. Choose another --output-dir.")
        if config["device"] != str(args.device):
            raise ValueError(f"Different devices in {case}. Choose another --output-dir.")
        print(f"Already finished: {key}", flush=True)
        return
    attempt = 1
    while (case / f"run-{attempt}").exists():
        attempt += 1
    args.output_dir = case / f"run-{attempt}"
    print(f"Starting {key} | attempt {attempt}", flush=True)
    run(args)
    rows = read_rows(args.output_dir / "budgets.csv")
    expected = set(product(args.models, [*args.checkpoint_epochs, args.epochs]))
    if {(r["model"], int(r["epochs"])) for r in rows} != expected or len(rows) != len(expected):
        raise RuntimeError(f"Incomplete checkpoint table: {case}")
    marker.write_text(args.output_dir.name + "\n", encoding="utf-8")


def planned_cases(options):
    """Keep repeats together but avoid coupling any model or scale with device warm-up."""
    for seed in options.seeds:
        rng = random.Random(seed)
        cells = list(product(options.k, options.factors, options.budgets))
        rng.shuffle(cells)
        for k, factor, budget in cells:
            models = list(options.models)
            rng.shuffle(models)
            args = settings(k, seed, budget, factor, options.device, models)
            if args:
                yield args


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "xpu", "mps", "auto"], default="auto")
    parser.add_argument("--k", nargs="+", type=float, default=STRENGTHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--budgets", nargs="+", type=int, choices=BUDGETS, default=BUDGETS)
    parser.add_argument("--factors", nargs="+", type=int, choices=(1, 8), default=(1, 8))
    parser.add_argument("--models", nargs="+", choices=LEARNED, default=LEARNED)
    parser.add_argument("--output-dir", type=Path, default=Path("results/scaling"))
    options = parser.parse_args(argv)
    for args in planned_cases(options):
        run_case(options.output_dir, args)


if __name__ == "__main__":
    main()
