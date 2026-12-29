"""Score saved weights on a fresh set of paired initial states without training again."""

import argparse
import json
from pathlib import Path

import torch

from .cli import resolve_device
from .data import make_splits
from .evaluation import evaluate
from .experiment import _write_csv
from .models import CONTROLS, build_model


def load_predictor(path: Path, device: str | torch.device = "cpu"):
    """Rebuild a trained forecaster with its original observation mask."""
    saved = torch.load(path, weights_only=True, map_location="cpu")
    model = build_model(saved["model"], **saved["config"])
    model.load_state_dict(saved["state_dict"])
    return model.eval().to(device)


def predictors(folder: Path, config: dict, seed: int, device: torch.device):
    """Iterate lazily so even a large model suite needs only one model at a time."""
    for name in config["models"]:
        if name in CONTROLS:
            model = build_model(name, config["window"], 1, 1, 1, 0, config["observation"])
        else:
            path = folder / f"{name}-{seed}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Train with --save-models first.")
            model = load_predictor(path, device)
        yield name, model


def retest(folder: Path, device: torch.device, offset: int, test_count: int | None = None):
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    system = config.get("system", "standard")
    window = config["window"]
    count = config["test_trajectories"] if test_count is None else test_count
    rows = []
    for seed in config["seeds"]:
        data_seed = seed + offset
        # Training size doesn't affect the independent test stream.
        _, _, test = make_splits(config["k"], 2, count, config["steps"], data_seed, system=system)
        test = torch.as_tensor(test, dtype=torch.float32, device=device)
        for name, model in predictors(folder, config, seed, device):
            scores, _, _, _ = evaluate(
                model,
                test,
                window,
                config["horizon"],
                2 * config["batch_size"],
                device,
                config["threshold"],
            )
            rows.append(
                {
                    "system": system,
                    "k": config["k"],
                    "observation": config["observation"],
                    "model": name,
                    "seed": seed,
                    "test_seed": data_seed,
                    "test_trajectories": count,
                    "device": str(device),
                    **scores,
                }
            )
        print(f"{folder.name} | training seed {seed} | test seed {data_seed}", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folders", nargs="+", type=Path, help="Condition folders containing config.json and weights"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "xpu", "mps"), default="auto")
    parser.add_argument(
        "--offset",
        type=int,
        default=10000,
        help="Add to each seed. Zero replays the original test set.",
    )
    parser.add_argument(
        "--test-trajectories", type=int, help="Default: number used for training-time evaluation"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.offset < 0 or (args.test_trajectories is not None and args.test_trajectories < 1):
        parser.error("Expected a nonnegative offset and a positive trajectory count")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    device = resolve_device(args.device)
    rows = []
    for folder in args.folders:
        rows.extend(retest(folder, device, args.offset, args.test_trajectories))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output, rows)


if __name__ == "__main__":
    main()
