"""Command-line interface for training and paired comparisons."""

import argparse
import math
import os
from datetime import datetime
from pathlib import Path

import torch

from .data import SYSTEMS
from .models import MODEL_NAMES


def resolve_device(requested: str) -> torch.device:
    available = {
        "cuda": torch.cuda.is_available,
        "xpu": torch.xpu.is_available,
        "mps": torch.backends.mps.is_available,
        "cpu": lambda: True,
    }
    if requested == "auto":
        return torch.device(next(name for name, check in available.items() if check()))
    if not available[requested]():
        raise ValueError(
            f"{requested} is unavailable with torch {torch.__version__}. "
            "Check the driver and PyTorch build, or use --device cpu."
        )
    return torch.device(requested)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and compare trajectory predictors on the standard map.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=(*MODEL_NAMES, "all"),
        default=["transformer"],
        help="Models to evaluate on shared trajectories",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "xpu", "cuda", "mps"),
        default="auto",
        help="Auto prefers CUDA, XPU, MPS, then CPU",
    )
    parser.add_argument(
        "--system",
        choices=tuple(SYSTEMS),
        default="standard",
        help="Use harper or cat for cross-system checks with full observations",
    )
    parser.add_argument(
        "--k",
        type=float,
        nargs="+",
        help="Fit each K separately. Defaults: standard 0.2, harper K=L=1.5, cat fixed at 1",
    )
    parser.add_argument(
        "--observation",
        choices=("full", "angle", "last-angle"),
        default=["full"],
        nargs="+",
        help="Full state, angle history or just the last angle. Predict both coordinates.",
    )
    parser.add_argument(
        "--seeds",
        "--seed",
        nargs="+",
        type=int,
        default=[42],
        help="Repeat the complete, paired experiment for each seed",
    )
    parser.add_argument(
        "--trajectories", type=int, default=256, help="Train + validation trajectories"
    )
    parser.add_argument(
        "--train-multiplier",
        type=int,
        default=1,
        help="Multiply the training split by adding independent trajectories, keeping validation and test fixed",
    )
    parser.add_argument(
        "--test-trajectories", type=int, default=128, help="Independent test trajectories"
    )
    parser.add_argument("--steps", type=int, default=100, help="Length of each trajectory")
    parser.add_argument("--window", type=int, default=10, help="Number of observed states")
    parser.add_argument(
        "--horizon", type=int, default=50, help="Open-loop steps per test trajectory"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Valid prediction prefix ends when coordinate RMS error exceeds this many radians",
    )
    parser.add_argument(
        "--epochs", type=int, default=15, help="Training epochs for each learned model"
    )
    parser.add_argument(
        "--selection-interval",
        type=int,
        default=1,
        help="Use every Nth epoch for weight selection and learning rate decisions. "
        "Budgets shorter than N select within the available early epochs.",
    )
    parser.add_argument(
        "--checkpoint-epochs",
        type=int,
        nargs="+",
        default=[],
        help="Also score the best validation checkpoint up to each earlier epoch after training",
    )
    parser.add_argument("--batch-size", type=int, default=512, help="Training batch size")
    parser.add_argument("--lr", type=float, default=0.002, help="Initial AdamW learning rate")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--hidden", type=int, default=64, help="Hidden width")
    size.add_argument(
        "--parameter-budget",
        type=int,
        help="Choose the nearest hidden width to this trainable parameter count",
    )
    parser.add_argument("--layers", type=int, default=2, help="Recurrent or Transformer layers")
    parser.add_argument("--heads", type=int, default=4, help="Transformer attention heads")
    parser.add_argument("--dropout", type=float, default=0.05, help="Dropout probability")
    parser.add_argument(
        "--threads",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="PyTorch intra-op CPU threads",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Output folder, defaults to results/<timestamp>"
    )
    parser.add_argument(
        "--save-models", action="store_true", help="Save validation-selected weights"
    )
    parser.add_argument("--quiet", action="store_true", help="Hide per-epoch logs")
    plots = parser.add_mutually_exclusive_group()
    plots.add_argument("--no-plots", action="store_true", help="Skip plotting and write only data")
    plots.add_argument("--show", action="store_true", help="Also display plots after training")
    args = parser.parse_args(argv)
    if args.k is None:
        args.k = [{"standard": 0.2, "harper": 1.5, "cat": 1.0}[args.system]]
    if args.system == "cat" and args.k != [1.0]:
        parser.error("The Arnold cat map has a fixed unit shear. Omit --k or use --k 1.")
    if args.system != "standard" and args.observation != ["full"]:
        parser.error("The partial observation experiments are defined for --system standard")
    if "all" in args.models:
        if len(args.models) != 1:
            parser.error("Use --models all by itself")
        args.models = list(MODEL_NAMES)
    if any(
        len(set(seq)) != len(seq) for seq in (args.models, args.seeds, args.k, args.observation)
    ):
        parser.error("Model names, seeds, K values and observation modes must be unique")
    if any(not 0 <= seed < 2**63 for seed in args.seeds):
        parser.error("Seeds must be in [0, 2**63)")
    if args.trajectories < 2:
        parser.error("--trajectories must be at least 2 for a train/validation split")
    if sorted(set(args.checkpoint_epochs)) != args.checkpoint_epochs or any(
        not 0 < epoch < args.epochs for epoch in args.checkpoint_epochs
    ):
        parser.error("--checkpoint-epochs must increase strictly from 1 to less than --epochs")
    for key in (
        "train_multiplier",
        "test_trajectories",
        "window",
        "horizon",
        "epochs",
        "selection_interval",
        "batch_size",
        "hidden",
        "layers",
        "heads",
        "threads",
    ):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.window + args.horizon > args.steps:
        parser.error("--window + --horizon must not exceed --steps")
    if not 0 < args.threshold <= math.pi:
        parser.error("--threshold must be in (0, pi]")
    if args.parameter_budget is not None and args.parameter_budget < 1:
        parser.error("--parameter-budget must be positive")
    if args.parameter_budget is None and "transformer" in args.models and args.hidden % args.heads:
        parser.error("--hidden must be divisible by --heads for the Transformer")
    if (
        not all(map(math.isfinite, args.k))
        or not 0 <= args.dropout < 1
        or not 0 < args.lr < math.inf
    ):
        parser.error("Expected finite K, 0 <= dropout < 1 and finite positive learning rate")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.output_dir is None:
        args.output_dir = Path("results") / stamp
    elif (args.output_dir / "config.json").is_file() or any(
        args.output_dir.glob("k-*/config.json")
    ):
        args.output_dir = args.output_dir / stamp
        print(f"Existing results preserved. New experiment directory: {args.output_dir}")
    try:
        args.device = resolve_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv=None):
    from .benchmark import run_suite

    run_suite(parse_args(argv))
