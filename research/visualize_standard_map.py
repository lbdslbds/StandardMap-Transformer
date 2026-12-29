"""Plot the phase space of the standard map without running a training experiment."""

import argparse
import math
from pathlib import Path

import numpy as np

if __package__:  # Imported by the root entry point.
    from .standard_map.data import simulate
else:  # Standalone research directory or installed top-level module.
    from standard_map.data import simulate


def standard_map_optimized(I0, theta0, K, steps):
    """Return action and angle arrays including the specified initial point."""
    path = simulate(np.array([I0, theta0]), K, steps)
    return path[:, 0], path[:, 1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=float, default=1.5)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--trajectories", type=int, default=10)
    parser.add_argument("--initial-i", type=float, default=1.0)
    parser.add_argument("--output", type=Path, help="Save a file instead of opening a window")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.trajectories < 1:
        parser.error("Steps and trajectories must be positive")
    if not (math.isfinite(args.initial_i) and math.isfinite(args.k)):
        parser.error("Initial action and K must be finite")

    import matplotlib

    if args.output:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    theta = np.linspace(0, math.tau, args.trajectories, endpoint=False)
    initial = np.column_stack((np.full_like(theta, args.initial_i), theta))
    paths = simulate(initial, args.k, args.steps)
    fig, ax = plt.subplots(figsize=(11, 7), layout="constrained")
    colors = plt.colormaps["cividis"](np.linspace(0, 0.96, len(theta)))
    for angle, path, color in zip(theta, paths, colors, strict=True):
        ax.scatter(
            path[:, 1], path[:, 0], s=2, color=color, alpha=0.8, label=rf"$\theta_0={angle:.2f}$"
        )
    fonts = {item.name for item in font_manager.fontManager.ttflist}
    font = next(
        (f for f in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "PingFang SC") if f in fonts),
        None,
    )
    if font:
        ax.set_title(f"标准映射相空间图   K = {args.k:g}", fontfamily=font, fontsize=16)
        ax.set_xlabel("角度 θ (rad)", fontfamily=font)
        ax.set_ylabel("作用量 I (rad)", fontfamily=font)
    else:
        ax.set(
            title=f"Standard map phase space   K = {args.k:g}",
            xlabel="Angle θ (rad)",
            ylabel="Action I (rad)",
        )
    ax.set(xlim=(0, math.tau), ylim=(0, math.tau))
    ax.grid(alpha=0.2)
    if args.trajectories <= 10:
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=4)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=160)
        plt.close(fig)
    else:
        plt.show()


if __name__ == "__main__":
    main()
