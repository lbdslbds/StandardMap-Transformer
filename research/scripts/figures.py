"""Headless summary figures. All numbers come from the public, audited tables."""

import math
from pathlib import Path

import matplotlib
import numpy as np

from standard_map.plots import COLORS, LABELS
from standard_map.report import read_rows

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter

HERE = Path("docs/results")
INK = "#152f45"
GRAY = "#486076"
TEAL = "#007f78"
STRENGTHS = (0.2, 1.5, 5.0)


def heading(fig, title, caption):
    fig.text(0.035, 0.936, title, weight="bold", fontsize=20, color=INK)
    fig.text(0.035, 0.894, caption, fontsize=11.5, color=GRAY)


def finish(fig, name, note):
    fig.text(0.035, 0.035, note, fontsize=10.5, color=GRAY)
    fig.savefig(HERE / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)


def axis(ax):
    for edge in ax.spines.values():
        edge.set_visible(False)
    ax.tick_params(length=0, pad=6, colors=GRAY, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d9e3e9", lw=0.9)


def long_plot():
    scores = read_rows(HERE / "long_errors.csv")
    valid = read_rows(HERE / "long_survival.csv")
    names = ("mlp", "ssm", "kan", "transformer", "cfc", "linear")
    fig, panels = plt.subplots(2, 3, figsize=(14, 8.4))
    fig.subplots_adjust(top=0.75, bottom=0.14, left=0.087, right=0.965, wspace=0.17, hspace=0.34)
    heading(
        fig,
        "How long does each forecast track its trajectory?",
        "12 training seeds   /   256 fresh initial states per seed   /   8 observed states   /   no further observations",
    )
    x = np.array(sorted({int(s["horizon"]) for s in scores}))
    for col, k in enumerate(STRENGTHS):
        upper, lower = panels[:, col]
        upper.set_title(f"K = {k:g}", fontsize=14, loc="left", weight="bold", color=INK, pad=10)
        for ax in (upper, lower):
            axis(ax)
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 25, 50, 100, 200, 500])
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.minorticks_off()
            ax.set_xlim(0.94, 540)
        upper.set_ylim(-0.02, 1.02)
        upper.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        lower.set_ylim(-0.02, 1.92)
        lower.set_yticks([0, 0.5, 1, 1.5, 1.814], ["0", "0.5", "1", "1.5", "1.814"])
        lower.axhline(math.pi / math.sqrt(3), color=GRAY, lw=1.4, linestyle="--")
        lower.set_xlabel("Forecast length (log scale)", labelpad=9, color=GRAY)
        if col == 0:
            upper.set_ylabel("Still within 0.3 rad", fontsize=12, color=INK, labelpad=9)
            lower.set_ylabel("Cumulative RMSE (rad)", fontsize=12, color=INK, labelpad=9)
        for name in names:
            for ax, table, metric in [
                (upper, valid, "valid_through_horizon_mean"),
                (lower, scores, "rollout_rmse_mean"),
            ]:
                cells = {
                    int(r["horizon"]): float(r[metric])
                    for r in table
                    if r["model"] == name
                    and float(r["k"]) == k
                    and r.get("threshold", "0.3") == "0.3"
                }
                y = [cells[step] for step in x]
                ax.plot(
                    x,
                    y,
                    label=LABELS[name],
                    lw=2,
                    color=COLORS[name],
                    linestyle=":" if name == "linear" else "-",
                    marker="o",
                    markersize=3.7,
                )
    fig.legend(
        *panels[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.874),
        ncols=len(names),
        frameon=False,
        fontsize=11.5,
    )
    finish(
        fig,
        "long",
        "The top row counts trajectories that never crossed the threshold. The dashed line marks the uniform-error reference (π / √3).",
    )


def difficulty_plot():
    rates = read_rows(HERE / "difficulty_ftle.csv")
    results = read_rows(HERE / "difficulty.csv")
    ks = [float(r["k"]) for r in rates]
    names = list(LABELS)
    values = {(float(s["k"]), s["model"]): float(s["valid_steps_mean"]) for s in results}
    grid = np.array([[values[k, n] for k in ks] for n in names])
    fig, (top, table) = plt.subplots(2, 1, figsize=(14, 9), gridspec_kw={"height_ratios": [1, 3.4]})
    fig.subplots_adjust(left=0.16, right=0.967, top=0.824, bottom=0.103, hspace=0.29)
    heading(
        fig,
        "Prediction difficulty across 12 kick strengths",
        "6 paired seeds   /   128 trajectories per seed   /   50 forecast steps   /   equal-width training",
    )
    axis(top)
    x = np.arange(len(ks))
    height = np.array([float(r["mean_ftle_mean"]) for r in rates])
    top.bar(x, height, color=TEAL, width=0.64)
    top.set_xlim(-0.5, len(ks) - 0.5)
    top.set_ylim(0, 1.23 * max(height))
    top.set_xticks([])
    top.set_ylabel("Mean 50-step FTLE", color=INK, fontsize=11)
    for col, v in enumerate(height):
        top.text(col, v + 0.035, f"{v:.2f}", fontsize=10.5, color=INK, ha="center")
    table.imshow(grid, aspect="auto", cmap="Blues", vmin=0, vmax=50)
    table.set_xticks(x, [f"K={k:g}" for k in ks])
    table.xaxis.tick_top()
    table.set_yticks(np.arange(len(names)), [LABELS[n] for n in names])
    table.tick_params(length=0, pad=8, labelsize=11, colors=INK)
    for edge in table.spines.values():
        edge.set_visible(False)
    for i, j in np.ndindex(grid.shape):
        v = grid[i, j]
        table.text(
            j,
            i,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=10.5,
            color="white" if v > 30 else INK,
            weight="bold" if v == grid[:, j].max() else "normal",
        )
    finish(
        fig,
        "difficulty",
        "Cells show mean consecutive valid steps (0.3 rad threshold). Darker means longer on one common scale. Columns are discrete K settings.",
    )


def sensitivity_plot():
    from standard_map.data import simulate
    from standard_map.evaluation import finite_time_lyapunov

    scores = read_rows(HERE / "sensitivity_octiles.csv")
    points = (np.arange(144) + 0.5) * math.tau / 144
    angles, action = np.meshgrid(points, points)
    states = np.column_stack((action.ravel(), angles.ravel()))
    fig, panels = plt.subplots(
        2, 3, figsize=(13.8, 9.3), gridspec_kw={"height_ratios": [1.05, 0.82]}
    )
    fig.subplots_adjust(left=0.083, right=0.891, top=0.802, bottom=0.18, hspace=0.42, wspace=0.22)
    heading(
        fig,
        "How much does the starting state matter?",
        "Top panels show local stretching over 50 steps. Lines show mean valid forecast length by sensitivity group.",
    )
    for col, k in enumerate(STRENGTHS):
        top, bottom = panels[:, col]
        paths = simulate(states, k, 49)
        intensity = finite_time_lyapunov(paths[:, :, 1], k).reshape(action.shape)
        mesh = top.imshow(
            intensity,
            origin="lower",
            extent=(0, math.tau, 0, math.tau),
            vmin=0,
            vmax=1.25,
            cmap="viridis",
            interpolation="nearest",
        )
        top.set_title(f"K = {k:g}", fontsize=14, color=INK, weight="bold", pad=9)
        for set_ticks in (top.set_xticks, top.set_yticks):
            set_ticks([0, math.pi, math.tau], ["0", "π", "2π"])
        top.set_xlabel("Initial angle θ (rad)", color=GRAY)
        top.tick_params(colors=GRAY)
        if col == 0:
            top.set_ylabel("Initial action I (rad)", color=GRAY)
            bottom.set_ylabel("Valid steps", fontsize=12, color=INK)
        axis(bottom)
        x = np.arange(1, 9)
        for name in ("mlp", "ssm", "kan", "transformer", "cfc", "ltc"):
            lookup = {
                int(r["octile"]): float(r["valid_steps_mean"])
                for r in scores
                if float(r["k"]) == k and r["model"] == name
            }
            bottom.plot(
                x,
                [lookup[i] for i in x],
                lw=2.1,
                label=LABELS[name],
                color=COLORS[name],
                marker="o",
                ms=4,
            )
        bottom.set_xticks([1, 4.5, 8], ["Lowest", "FTLE group", "Highest"])
        bottom.set_ylim(0, 50)
    bar = fig.colorbar(mesh, cax=fig.add_axes((0.91, 0.521, 0.012, 0.266)), extend="max")
    bar.set_label("50-step FTLE", color=GRAY)
    bar.ax.tick_params(colors=GRAY)
    fig.legend(
        *panels[1, 0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.071),
        ncols=6,
        fontsize=11,
        frameon=False,
    )
    finish(
        fig,
        "sensitivity",
        "Each group contains 16 trajectories per seed, sorted within seed by true future FTLE. The model never observes the future FTLE.",
    )


if __name__ == "__main__":
    long_plot()
    difficulty_plot()
    sensitivity_plot()
