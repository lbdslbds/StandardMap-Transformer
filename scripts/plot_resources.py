"""Draw cost and matched-update figures from the same published tables as the dashboard."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from standard_map.plots import LABELS
from standard_map.report import read_rows

from .figures import GRAY, HERE, INK, STRENGTHS, TEAL, axis, finish, heading, plt
from .stats import pareto_front

MODELS = tuple(n for n in LABELS if n not in ("persistence", "drift"))


def canvas(names, title, caption, labels, size=14.3):
    fig, panels = plt.subplots(1, 3, figsize=(size, 7.9), sharey=True)
    fig.subplots_adjust(left=0.132, right=0.97, top=0.766, bottom=0.118, wspace=0.065)
    heading(fig, title, caption)
    for k, ax in zip(STRENGTHS, panels, strict=True):
        ax.set_title(f"K = {k:g}", pad=13, fontsize=14, weight="bold", color=INK)
        ax.set_xticks(range(len(labels)), labels)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names])
        ax.tick_params(labelsize=10.5, colors=INK, length=0, pad=9)
        for edge in ax.spines.values():
            edge.set_visible(False)
    return fig, panels


def timing_plot():
    rows = read_rows(HERE / "timed.csv")
    caps = ("2s", "4s", "8s", "16ep")
    lookup = {(float(r["k"]), r["model"], r["budget"]): r for r in rows}
    fig, panels = canvas(
        MODELS,
        "Which predictors work within a fixed training budget?",
        "50-step RMSE in radians   /   lower is better   /   sequential XPU runs   /   width 64   /   16 epochs as a separate control",
        ("2 sec", "4 sec", "8 sec", "16 epochs"),
    )
    for k, ax in zip(STRENGTHS, panels, strict=True):
        grid = np.array(
            [
                [
                    float(lookup.get((k, n, cap), {}).get("rollout_rmse_mean", np.nan))
                    for cap in caps
                ]
                for n in MODELS
            ]
        )
        order = (grid[:, None, :] > grid[None, :, :]).sum(axis=1)
        colors = np.where(np.isfinite(grid), 1 - order / (len(MODELS) - 1), np.nan)
        ax.imshow(colors, aspect="auto", vmin=0, vmax=1, cmap="Blues")
        for i, j in np.ndindex(grid.shape):
            v = grid[i, j]
            ax.text(
                j,
                i,
                f"{v:.4f}" if np.isfinite(v) else "—",
                ha="center",
                va="center",
                color="white" if colors[i, j] > 0.58 else INK,
                fontsize=10.5,
                weight="bold" if order[i, j] == 0 else "normal",
            )
        for j, cap in enumerate(caps):
            n = lookup.get((k, MODELS[0], cap), {}).get("runs", 0)
            ax.text(j, len(MODELS) - 0.07, f"n = {n}", ha="center", color=GRAY, fontsize=10)
    finish(
        fig,
        "timing",
        "Darker cells rank higher within each column. Only seeds with a complete epoch for every model enter each comparison.",
    )


def scaling_plot():
    """Show signed changes from one baseline within every row and K, without rank shading."""
    rows = read_rows(HERE / "scaling.csv")
    models = tuple(n for n in MODELS if n != "linear")
    cells = ((18698, 1), (233782, 1), (18698, 8), (233782, 8))
    lookup = {
        (float(r["k"]), r["model"], int(r["budget"]), int(r["factor"])): float(
            r["rollout_rmse_mean"]
        )
        for r in rows
        if int(r["updates"]) == 768
    }
    grid = np.array([[[lookup[k, n, b, f] for b, f in cells] for n in models] for k in STRENGTHS])
    gains = grid[:, :, :1] - grid
    scale = max(abs(gains).max(), 1e-9)
    cmap = LinearSegmentedColormap.from_list("gain", ["#974224", "#fffefe", "#007067"])
    fig, panels = canvas(
        models,
        "Which architectures gain from larger models or more data?",
        "768 updates   /   1,723,392 windows per run   /   6 paired seeds   /   base RMSE at 18.7k parameters and 153 trajectories",
        ("Base", "+ Size", "+ Data", "+ Both"),
    )
    for k, ax in enumerate(panels):
        fill = cmap(0.5 + 0.5 * gains[k] / scale)
        fill[:, 0] = (0.92, 0.94, 0.96, 1)
        ax.imshow(fill, aspect="auto")
        for i, j in np.ndindex(grid[k].shape):
            v = grid[k, i, j] if j == 0 else gains[k, i, j]
            text = f"{v:.4f}" if not j else f"{v:+.4f}"
            ink = "white" if j and abs(v) > 0.73 * scale else INK
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color=ink,
                fontsize=10.6,
                weight="bold" if j and v > 0 and v == gains[k, i].max() else "normal",
            )
    finish(
        fig,
        "scaling",
        "Signed gain = base RMSE minus new RMSE (rad). Positive values improve. Size increases to 233.8k parameters, data to 1,224 trajectories.",
    )


def cost_plot():
    """Connect only the undominated means. Axis ranges are independent across K."""
    data = read_rows(HERE / "selected.csv")
    fig, panels = plt.subplots(1, 3, figsize=(15.4, 7.3))
    fig.subplots_adjust(left=0.069, right=0.971, top=0.765, bottom=0.17, wspace=0.25)
    heading(
        fig,
        "Prediction error and training time after model selection",
        "Six held-out seeds   /   each architecture chooses its size, data volume and training duration on other seeds   /   lower left is better",
    )
    # Offsets are in points, so annotation size is independent of the numeric scale.
    offsets = (
        {
            "ltc": (-13, 12),
            "mingru": (-10, -11),
            "kan": (12, 4),
            "lstm": (-2, -13),
            "ssm": (-6, 11),
        },
        {
            "gru": (-8, 4),
            "lstm": (11, -5),
            "kan": (11, 9),
            "cfc": (-8, 6),
            "ltc": (7, 5),
            "mingru": (-4, 11),
            "transformer": (-9, 1),
            "ssm": (-9, -10),
        },
        {
            "gru": (-8, -12),
            "lstm": (54, -20),
            "transformer": (14, 20),
            "cfc": (-10, 3),
            "kan": (-9, 1),
            "ltc": (-9, 2),
            "mingru": (-9, 3),
            "ssm": (-9, -9),
        },
    )
    for col, (k, ax) in enumerate(zip(STRENGTHS, panels, strict=True)):
        group = [r for r in data if float(r["k"]) == k]
        flags = pareto_front(
            [
                {f: float(row[f]) for f in ("train_seconds_mean", "rollout_rmse_mean")}
                for row in group
            ],
            "train_seconds_mean",
            "rollout_rmse_mean",
        )
        x = np.array([float(r["train_seconds_mean"]) for r in group])
        y = np.array([float(r["rollout_rmse_mean"]) for r in group])
        axis(ax)
        ax.set_title(f"K = {k:g}", weight="bold", color=INK, pad=14, fontsize=14)
        ax.set_xscale("log")
        ax.set_xlim(min(0.33, x.min() / 1.7), max(350, x.max() * 1.75))
        ax.set_xticks([0.5, 1, 3, 10, 30, 100, 300], ["0.5", "1", "3", "10", "30", "100", "300"])
        ax.minorticks_off()
        ax.set_xlabel("Mean training time (s, log scale)", color=GRAY, labelpad=10)
        if col == 0:
            ax.set_ylabel("50-step rollout RMSE (rad)", color=INK, labelpad=10)
        margin = 0.12 * np.ptp(y)
        ax.set_ylim(y.min() - margin, y.max() + margin)
        front = np.flatnonzero(flags)
        front = front[x[front].argsort()]
        ax.step(x[front], y[front], where="post", color=TEAL, lw=1.15, alpha=0.63, zorder=2)
        for row, a, b, efficient in zip(group, x, y, flags, strict=True):
            m = row["model"]
            ink = TEAL if efficient else GRAY
            ax.scatter(
                a,
                b,
                c=ink,
                s=68 if efficient else 37,
                marker="D" if efficient else "o",
                zorder=4,
                edgecolors="white",
                linewidths=0.8,
            )
            dx, dy = offsets[col].get(m, (9, 8) if efficient else (9, 3))
            title = "SSM" if m == "ssm" else LABELS[m]
            ax.annotate(
                title,
                (a, b),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="right" if dx < 0 else "left",
                va="center",
                fontsize=10,
                color=ink,
                weight="bold" if efficient else "normal",
                arrowprops={"arrowstyle": "-", "color": ink, "lw": 0.7, "shrinkB": 4}
                if np.hypot(dx, dy) > 12.5
                else None,
            )
    finish(
        fig,
        "cost_frontier",
        "Diamonds mark the training-time frontier. Time excludes the search itself. Vertical scales differ across panels. Small mean differences may not be reliable.",
    )


if __name__ == "__main__":
    timing_plot()
    scaling_plot()
    cost_plot()
