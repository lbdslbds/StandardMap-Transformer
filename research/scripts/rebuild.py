"""Rebuild the research pages from saved experiments, without training or XPU access."""

import argparse
import json
import shutil
import tempfile
from contextlib import chdir
from pathlib import Path

EXPERIMENTS = (
    "main",
    "observations",
    "matched",
    "controls",
    "reversal",
    "harper",
    "cat",
    "lorenz",
    "audit",
    "k-sweep",
    "long4",
    "profiles",
    "repeat_profiles",
    "timed",
    "repeat_timed",
    "scaling",
    "scale-long",
    "rollout-cost",
    "rollout-quality",
    "preferences-16ep",
    "timed-search",
    "prospective",
    "compute-transfer",
    "observed",
)
DEST = Path("docs/results")


def stage(source, work):
    """Copy only the inputs used by the exporters. Never seed the output with old tables."""
    missing = [name for name in EXPERIMENTS if not (source / "results" / name).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Missing experiment folders: {', '.join(missing)}. "
            "Use the full archive, or run python -m scripts.verify_results for the compact one."
        )
    for name in EXPERIMENTS:
        folder = source / "results" / name
        for file in folder.rglob("*"):
            if not file.is_file() or file.is_symlink():
                continue
            if name in ("rollout-cost", "rollout-quality") and file.stem.startswith("rollout_"):
                continue
            if not (
                file.suffix in (".csv", ".json")
                or file.name == "completed.txt"
                or (name == "prospective" and file.suffix == ".pt")
                or (
                    name in ("observed", "compute-transfer")
                    and file.parent == folder / "lstm-replay"
                    and file.suffix == ".pt"
                )
            ):
                continue
            dst = work / file.relative_to(source)
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(file, dst)
    path = Path("data/observed")
    shutil.copytree(source / path, work / path)


def export_recorded_replays():
    """Read individual measurement trials, bypassing the hardware measurement entry points."""
    from standard_map.experiment import _write_csv
    from standard_map.report import read_rows

    from .run_rollout_cost import TRIALS, reduce_trials
    from .run_rollout_quality import join_times
    from .scale_long import export_cases

    root = Path("results")
    export_cases(root / "scaling", root / "scale-long", DEST)
    cost, quality = root / "rollout-cost", root / "rollout-quality"
    settings = [
        json.loads((p / "settings.json").read_text(encoding="utf-8")) for p in (cost, quality)
    ]
    if settings[0] != settings[1] or settings[0]["trials"] != list(TRIALS):
        raise ValueError("Timing and accuracy measurements used different settings")

    def inputs(folder):
        records = []
        for trial in TRIALS:
            batch = read_rows(folder / f"trial-{trial}.csv")
            if not batch or any(int(row["trial"]) != trial for row in batch):
                raise ValueError(f"Incorrect recording at {folder}, trial {trial}")
            records.extend(batch)
        return records

    trials, scores = inputs(cost), inputs(quality)
    # The original join reads the serialized timings. Keep the same string-valued keys.
    _write_csv(DEST / "rollout_cost_trials.csv", trials)
    _write_csv(DEST / "rollout_cost.csv", reduce_trials(trials))
    summary = join_times(scores, read_rows(DEST / "rollout_cost.csv"))
    _write_csv(DEST / "rollout_quality_seeds.csv", scores)
    _write_csv(DEST / "rollout_quality.csv", summary)


def rebuild():
    from . import (
        budget_stability,
        calibration_stability,
        dashboard,
        deployment,
        diagnose_transfer,
        export_compute_transfer,
        export_dynamics,
        export_observed,
        export_preferences,
        export_prospective,
        export_resources,
        export_study,
        export_timed_search,
        figures,
        plot_resources,
        plot_transfer,
        screening,
        structure,
        transfer_sensitivity,
        verify_results,
    )

    export_study.main()
    export_dynamics.main()
    structure.main()
    figures.long_plot()
    figures.difficulty_plot()
    figures.sensitivity_plot()
    export_resources.main()
    plot_resources.timing_plot()
    plot_resources.scaling_plot()
    plot_resources.cost_plot()
    export_recorded_replays()
    deployment.main(["--publish"])
    export_preferences.main()
    export_prospective.main()
    diagnose_transfer.main()
    export_timed_search.main()
    calibration_stability.main()
    export_compute_transfer.main()
    # export_observed verifies the original frozen plan. Never regenerate it here.
    export_observed.main()
    budget_stability.main()
    transfer_sensitivity.main()
    screening.main()
    verify_results.main()
    plot_transfer.main()
    dashboard.build(DEST)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--output-dir", type=Path, default=Path("results/rebuilt"), help="New folder")
    out.add_argument(
        "--publish", action="store_true", help="Update docs/results after verification"
    )
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("Run without -O to retain all research checks.")
    source = Path.cwd()
    destination = source / (DEST if args.publish else args.output_dir)
    if not args.publish and destination.exists():
        parser.error("Choose a new --output-dir or use --publish to update docs/results.")
    with tempfile.TemporaryDirectory(prefix="standardmap-rebuild-") as directory:
        work = Path(directory)
        stage(source, work)
        with chdir(work):
            rebuild()
        destination.mkdir(parents=True, exist_ok=args.publish)
        files = list((work / DEST).iterdir())
        for item in files:
            shutil.copyfile(item, destination / item.name)
        print(f"Rebuilt {len(files)} verified files in {destination}")


if __name__ == "__main__":
    main()
